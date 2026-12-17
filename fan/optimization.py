"""离心风扇优化引擎：纯 numpy 的 NSGA-II + 轻量 RBF 代理模型。

本模块只依赖 numpy 与标准库，不依赖 sklearn。

方向约定（重要，供 UI/Viz 对接）：
- 全模块目标统一为 **"越大越优"（maximize）**：``Objective.sens`` 已把
  最小化目标取负，因此 eval_fn 返回的 ``objectives`` 直接用 sens 方向，
  NSGA-II 的非支配排序、拥挤距离、``best()`` 均按"越大越好（argmax）"处理。
- 变量在算法内部用归一化到 [0,1] 的连续向量表示；解码到实际物理区间时，
  int 变量四舍五入并裁剪回边界。
- ``OptimizationResult.objectives`` 形状 (N, M)，列顺序与
  ``problem.objectives`` 一致，值为 ``Objective.sens(metric)``（越大越好）。
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np

from .core import (
    VariableSpec,
    Objective,
    Constraint,
    ProblemSpec,
)

# 数值容差：cv <= 该值视为可行。
# 1e-6 与 delivered_capacity 内部静压比较的 +1e-6 数值容差对齐，
# 避免把"恰好压在静压边界上的最优风量解"误判为不可行。
_FEAS_TOL = 1e-6

# 强化学习（REINFORCE）超参数默认值。
_RL_MU_INIT = 0.5        # 策略均值 μ 初始（归一化空间中心）
_RL_SIGMA_INIT = 0.2     # 策略标准差 σ 初始
_RL_SIGMA_MIN = 0.05     # σ 下限，避免过早收敛 / 数值奇异
_RL_SIGMA_MAX = 0.5      # σ 上限，避免方差发散导致探索失控
_RL_PENALTY = 10.0       # 约束违反惩罚系数 λ（奖励 = Σw·norm(f) − λ·cv）


# ---------------------------------------------------------------------------
# 变量解码
# ---------------------------------------------------------------------------
def decode_vector(x: np.ndarray, variables: Sequence[VariableSpec]) -> np.ndarray:
    """把归一化 [0,1] 向量解码到实际变量区间。

    int 变量四舍五入为整数，并对所有变量裁剪回 [low, high]。
    """
    x = np.asarray(x, dtype=float)
    lo = np.array([v.low for v in variables], dtype=float)
    hi = np.array([v.high for v in variables], dtype=float)
    y = lo + x * (hi - lo)
    for i, v in enumerate(variables):
        if v.vtype in ("int", "categorical"):
            y[i] = float(round(y[i]))
    return np.clip(y, lo, hi)


def _sanitize_objective(obj, n_obj: int) -> np.ndarray:
    """把 eval_fn 返回的目标向量规整成长度 n_obj、NaN 置为最差(-inf，最大化)。"""
    obj = np.asarray(obj, dtype=float).ravel()
    if obj.size < n_obj:
        obj = np.concatenate([obj, np.full(int(n_obj - obj.size), -np.inf)])
    elif obj.size > n_obj:
        obj = obj[:n_obj]
    return np.where(np.isnan(obj), -np.inf, obj)


def _sanitize_cv(cv) -> float:
    c = float(cv)
    if np.isnan(c):
        return np.inf
    return c if c >= 0.0 else 0.0


# ---------------------------------------------------------------------------
# 非支配排序与拥挤距离
# ---------------------------------------------------------------------------
def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """最大化意义下 a 支配 b：所有分量 >= 且至少一个严格 >。"""
    return bool(np.all(a >= b)) and bool(np.any(a > b))


def non_dominated_sort(objectives: np.ndarray) -> List[np.ndarray]:
    """快速非支配排序，返回前缘列表（每个元素是索引数组，属于同一 Pareto 等级）。

    参数 objectives 已把 NaN 置为 -inf（最差，最大化方向）。
    """
    obj = np.asarray(objectives, dtype=float)
    n = obj.shape[0]
    fronts: List[List[int]] = []
    if n == 0:
        return fronts

    n_dom = np.zeros(n, dtype=int)          # 支配 p 的个体数
    dominated = [[] for _ in range(n)]      # 被 p 支配的个体集

    for p in range(n):
        for q in range(p + 1, n):
            if _dominates(obj[p], obj[q]):
                dominated[p].append(q)
                n_dom[q] += 1
            elif _dominates(obj[q], obj[p]):
                dominated[q].append(p)
                n_dom[p] += 1

    current = [i for i in range(n) if n_dom[i] == 0]
    while current:
        fronts.append(np.asarray(current, dtype=int))
        nxt: List[int] = []
        for p in current:
            for q in dominated[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        current = nxt
    return fronts


def crowding_distance(objectives: np.ndarray, fronts) -> np.ndarray:
    """计算每个个体的拥挤距离（同前缘内比较，边界个体拥挤距离为 +inf）。"""
    obj = np.asarray(objectives, dtype=float)
    n, m = obj.shape
    dist = np.zeros(n, dtype=float)
    for front in fronts:
        f = np.asarray(front, dtype=int)
        if f.size == 0:
            continue
        for j in range(m):
            order = f[np.argsort(obj[f, j])]
            dist[order[0]] = np.inf
            dist[order[-1]] = np.inf
            fmax = obj[order[-1], j]
            fmin = obj[order[0], j]
            span = fmax - fmin
            if span > 0.0 and len(order) > 2:
                for k in range(1, len(order) - 1):
                    dist[order[k]] += (
                        obj[order[k + 1], j] - obj[order[k - 1], j]
                    ) / span
    return dist


# ---------------------------------------------------------------------------
# 优化结果
# ---------------------------------------------------------------------------
class OptimizationResult:
    """一次优化运行的完整结果。

    字段
    ----
    population_x   : (N, d) 实际变量空间（已解码）的所有历史个体；
                     第 i 行可用 base_fan.from_vector(row, problem.variables) 重建 FanSpec。
    objectives     : (N, m) 目标值（maximize 方向，越大越优）；列顺序 = problem.objectives。
    cv             : (N,)   约束总违反量（>=0，0 表示可行）
    pareto_indices : list[int] 全局 Pareto 前缘在以上数组中的索引
    history        : list[dict] 逐代收敛记录
    problem        : ProblemSpec | None
    """

    def __init__(self, population_x, objectives, cv, pareto_indices,
                 history, problem=None):
        self.population_x = np.asarray(population_x, dtype=float)
        self.objectives = np.asarray(objectives, dtype=float)
        self.cv = np.asarray(cv, dtype=float)
        self.pareto_indices = [int(i) for i in pareto_indices]
        self.history = list(history)
        self.problem = problem

    def __len__(self) -> int:
        return self.objectives.shape[0]

    def _variable_names(self) -> List[str]:
        if self.problem is not None:
            return [v.name for v in self.problem.variables]
        return [f"x{j}" for j in range(self.population_x.shape[1])]

    def _objective_names(self) -> List[str]:
        if self.problem is not None:
            return [o.label or o.key or f"obj_{i}"
                    for i, o in enumerate(self.problem.objectives)]
        return [f"obj_{j}" for j in range(self.objectives.shape[1])]

    def best(self, objective_index: int = 0, feasible_only: bool = True) -> int:
        """返回满足约束（若要求）且第 objective_index 目标最优（最大）的个体索引。

        - feasible_only=True 且存在可行个体时，只在可行个体中挑选；
          若不存在可行个体，则回退到全体个体。
        - NaN / -inf 目标视为最差，优先被排除。
        """
        objs = self.objectives
        n = objs.shape[0]
        if n == 0:
            return -1
        feasible = np.asarray(self.cv, dtype=float) <= _FEAS_TOL
        if feasible_only and bool(feasible.any()):
            mask = feasible
        else:
            mask = np.ones(n, dtype=bool)

        vals = objs[:, objective_index].astype(float)
        valid = mask & np.isfinite(vals)
        if not bool(valid.any()):
            valid = mask
        idxs = np.nonzero(valid)[0]
        return int(idxs[int(np.argmax(vals[idxs]))])

    def front_objectives(self) -> np.ndarray:
        """Pareto 前沿目标值矩阵，shape (M, K)（M 目标 × K 个前沿解）。

        列顺序按 pareto_indices，目标顺序与 problem.objectives 一致。
        """
        m = self.objectives.shape[1]
        if not self.pareto_indices:
            return np.empty((m, 0), dtype=float)
        return self.objectives[np.asarray(self.pareto_indices, dtype=int)].T

    def rebuild_specs(self, base_fan, variables=None):
        """从 population_x 重建 FanSpec 列表（按个体顺序）。

        变量规格优先取显式 parameters，否则取 self.problem.variables。
        """
        if variables is None:
            if self.problem is None:
                raise ValueError("缺少 variables：请传入 parameters 或设置 result.problem")
            variables = self.problem.variables
        return [base_fan.from_vector(row, variables) for row in self.population_x]

    def to_dataframe(self):
        """若 pandas 可用返回 DataFrame，否则返回 list[dict]。"""
        var_names = self._variable_names()
        obj_names = self._objective_names()
        n = self.objectives.shape[0]
        pareto = set(self.pareto_indices)
        recs = []
        for i in range(n):
            row = {var_names[j]: float(self.population_x[i, j])
                   for j in range(self.population_x.shape[1])}
            row.update({obj_names[j]: float(self.objectives[i, j])
                        for j in range(self.objectives.shape[1])})
            row["cv"] = float(self.cv[i])
            row["feasible"] = bool(self.cv[i] <= _FEAS_TOL)
            row["pareto"] = bool(i in pareto)
            recs.append(row)
        try:
            import pandas as pd  # noqa: F401
            return pd.DataFrame(recs)
        except ImportError:
            return recs


# ---------------------------------------------------------------------------
# NSGA-II
# ---------------------------------------------------------------------------
class NSGA2:
    """纯 numpy 的 NSGA-II 多目标遗传算法（最大化方向，越大越优）。

    用法
    ----
    opt = NSGA2(problem, pop_size=80, seed=0)
    result = opt.run(eval_fn, generations=80)
    """

    def __init__(self, problem: ProblemSpec, pop_size: int = 80, seed: int = 0):
        self.problem = problem
        self.pop_size = int(pop_size)
        if self.pop_size % 2 == 1:
            self.pop_size += 1  # 交叉按成对进行，强制偶数
        if self.pop_size < 4:
            self.pop_size = 4
        self.seed = int(seed)
        self._rng = np.random.default_rng(seed)
        self.crossover_prob = 0.9
        self.sbx_eta = 20.0
        self.mut_eta = 20.0

    # ---- 解码 / 变异算子 ----
    def _decode(self, x: np.ndarray) -> np.ndarray:
        return decode_vector(x, self.problem.variables)

    def _sbx(self, p1: np.ndarray, p2: np.ndarray):
        eta = self.sbx_eta
        d = p1.shape[0]
        if self._rng.random() < self.crossover_prob:
            u = np.clip(self._rng.random(d), 1e-12, 1.0 - 1e-12)
            beta = np.where(
                u <= 0.5,
                (2.0 * u) ** (1.0 / (eta + 1.0)),
                (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0)),
            )
            c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
            c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
            return np.clip(c1, 0.0, 1.0), np.clip(c2, 0.0, 1.0)
        return p1.copy(), p2.copy()

    def _mutate(self, x: np.ndarray) -> np.ndarray:
        eta = self.mut_eta
        d = x.shape[0]
        child = x.copy()
        pm = 1.0 / d
        r = self._rng.random(d)
        for i in range(d):
            if r[i] < pm:
                u = self._rng.random()
                if u < 0.5:
                    delta = (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0
                else:
                    delta = 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0))
                child[i] = x[i] + delta
        return np.clip(child, 0.0, 1.0)

    def _tournament(self, i1: int, i2: int, cv, ranks, crowd) -> int:
        """二元锦标赛：先可行性，再 Pareto 等级，再拥挤距离。"""
        fa = cv[i1] <= _FEAS_TOL
        fb = cv[i2] <= _FEAS_TOL
        if fa != fb:
            return i1 if fa else i2
        if ranks[i1] != ranks[i2]:
            return i1 if ranks[i1] < ranks[i2] else i2
        if crowd[i1] != crowd[i2]:
            return i1 if crowd[i1] > crowd[i2] else i2
        return i1 if self._rng.random() < 0.5 else i2

    def _generation_summary(self, gen: int, pop_obj, pop_cv) -> dict:
        obj = np.asarray(pop_obj, dtype=float)
        cv = np.asarray(pop_cv, dtype=float)
        feasible = cv <= _FEAS_TOL
        mask = feasible if bool(feasible.any()) else np.ones(cv.shape[0], dtype=bool)
        best = []
        for j in range(obj.shape[1]):
            col = obj[:, j][mask]
            best.append(float(np.max(col)) if col.size else float("-inf"))
        return {
            "generation": int(gen),
            "best_objectives": best,
            "feasible_count": int(np.sum(feasible)),
        }

    def run(self, eval_fn: Callable, generations: int = 80,
            callback: Optional[Callable] = None) -> OptimizationResult:
        """运行 NSGA-II。

        参数
        ----
        eval_fn(x) -> (objectives: np.ndarray, cv: float)
            x 为归一化 [0,1] 向量（长度 = len(problem.variables)）；
            objectives 形状 (n_obj,)（越大越优），cv 为约束违反总量（>=0，0 可行）。
        callback(gen, pop_norm, pop_obj, pop_cv) 每代结束后调用（可选）。
        """
        d = len(self.problem.variables)
        n_obj = len(self.problem.objectives)
        if d == 0:
            raise ValueError("problem 至少需要一个变量")

        if n_obj == 0:
            probe_obj, _ = eval_fn(self._rng.random(d))
            n_obj = int(np.asarray(probe_obj, dtype=float).ravel().size)

        cache = {}          # 归一化键 -> (obj, cv)，同时用于去重
        all_x: List[np.ndarray] = []
        all_obj: List[np.ndarray] = []
        all_cv: List[float] = []

        def evaluate_one(x: np.ndarray):
            key = tuple(np.round(x, 12))
            hit = cache.get(key)
            if hit is not None:
                return hit[0], hit[1]
            raw_obj, raw_cv = eval_fn(x)
            obj = _sanitize_objective(raw_obj, n_obj)
            cv = _sanitize_cv(raw_cv)
            cache[key] = (obj, cv)
            all_x.append(self._decode(x))
            all_obj.append(obj)
            all_cv.append(cv)
            return obj, cv

        # 初始化种群
        pop = self._rng.random((self.pop_size, d))
        pop_obj = np.empty((self.pop_size, n_obj), dtype=float)
        pop_cv = np.empty(self.pop_size, dtype=float)
        for i in range(self.pop_size):
            obj, cv = evaluate_one(pop[i])
            pop_obj[i] = obj
            pop_cv[i] = cv

        history = [self._generation_summary(0, pop_obj, pop_cv)]

        for gen in range(1, int(generations) + 1):
            ranks = np.full(self.pop_size, -1, dtype=int)
            fronts = non_dominated_sort(pop_obj)
            for rank, front in enumerate(fronts):
                ranks[front] = rank
            crowd = crowding_distance(pop_obj, fronts)

            # 生成子代
            offspring = np.empty_like(pop)
            for i in range(0, self.pop_size, 2):
                p1 = self._tournament(
                    int(self._rng.integers(self.pop_size)),
                    int(self._rng.integers(self.pop_size)),
                    pop_cv, ranks, crowd)
                p2 = self._tournament(
                    int(self._rng.integers(self.pop_size)),
                    int(self._rng.integers(self.pop_size)),
                    pop_cv, ranks, crowd)
                c1, c2 = self._sbx(pop[p1], pop[p2])
                offspring[i] = self._mutate(c1)
                offspring[i + 1] = self._mutate(c2)

            off_obj = np.empty_like(pop_obj)
            off_cv = np.empty_like(pop_cv)
            for i in range(self.pop_size):
                obj, cv = evaluate_one(offspring[i])
                off_obj[i] = obj
                off_cv[i] = cv

            # 合并父代+子代，精英保留截断（可行性优先 -> rank -> 拥挤距离）
            merged = np.vstack([pop, offspring])
            merged_obj = np.vstack([pop_obj, off_obj])
            merged_cv = np.concatenate([pop_cv, off_cv])

            mfronts = non_dominated_sort(merged_obj)
            mranks = np.full(merged.shape[0], -1, dtype=int)
            for rank, front in enumerate(mfronts):
                mranks[front] = rank
            mcrowd = crowding_distance(merged_obj, mfronts)

            feas_flag = (merged_cv > _FEAS_TOL).astype(int)  # 0 可行，1 不可行
            order = sorted(
                range(merged.shape[0]),
                key=lambda k: (int(feas_flag[k]), int(mranks[k]), -float(mcrowd[k])),
            )
            selected = order[: self.pop_size]

            pop = merged[selected]
            pop_obj = merged_obj[selected]
            pop_cv = merged_cv[selected]

            history.append(self._generation_summary(gen, pop_obj, pop_cv))

            if callback is not None:
                callback(gen, pop, pop_obj, pop_cv)

        # 组装结果
        AX = np.asarray(all_x, dtype=float)
        AO = np.asarray(all_obj, dtype=float)
        AC = np.asarray(all_cv, dtype=float)
        pareto = []
        if AO.shape[0] > 0:
            # 优先在可行个体上取全局 Pareto 前缘；无可行个体则退化为全体
            feas_all = AC <= _FEAS_TOL
            scope = feas_all if bool(feas_all.any()) else np.ones(AO.shape[0], dtype=bool)
            s_idx = np.nonzero(scope)[0]
            fronts_all = non_dominated_sort(AO[s_idx])
            if fronts_all:
                pareto = [int(s_idx[i]) for i in np.asarray(fronts_all[0], dtype=int)]
        return OptimizationResult(AX, AO, AC, pareto, history, self.problem)


# ---------------------------------------------------------------------------
# 轻量 RBF 代理模型
# ---------------------------------------------------------------------------
def _cdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim == 1:
        A = A[None, :]
    if B.ndim == 1:
        B = B[None, :]
    d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=2)
    return np.sqrt(np.maximum(d2, 0.0))


class RBFModel:
    """轻量径向基函数插值代理（高斯核）。

    原理：在训练点 X 上构造核矩阵 Φ_ij = φ(||x_i - x_j||)，解线性方程组
    Φ W = Y 得到权重 W，预测时 Yq = K(Xq, X) @ W。

    核：φ(r) = exp(-(r/h)^2)，h 取样本两两距离的均值（启发式）。
    抗奇异：样本数超过 max_centers 时随机抽子集；求解时加 Ridge 正则，
    遇奇异再退化为最小二乘。
    """

    def __init__(self, regularization: float = 1e-8, max_centers: int = 200,
                 seed: int = 0):
        self.regularization = float(regularization)
        self.max_centers = int(max_centers)
        self.seed = int(seed)
        self._rng = np.random.default_rng(seed)
        self.X_: Optional[np.ndarray] = None
        self.W_: Optional[np.ndarray] = None
        self.h_: float = 1.0

    def _heuristic_h(self, X: np.ndarray) -> float:
        n = X.shape[0]
        if n < 2:
            return 1.0
        r = _cdist(X, X)
        iu = np.triu_indices(n, 1)
        vals = r[iu]
        vals = vals[vals > 0.0]
        if vals.size == 0:
            return 1.0
        h = float(np.mean(vals))
        if not np.isfinite(h) or h <= 0.0:
            return 1.0
        return h

    def _kernel(self, r: np.ndarray) -> np.ndarray:
        return np.exp(-((r / self.h_) ** 2))

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "RBFModel":
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        n = X.shape[0]
        if n > self.max_centers:
            idx = self._rng.choice(n, self.max_centers, replace=False)
            X = X[idx]
            Y = Y[idx]
            n = self.max_centers

        self.X_ = X
        self.h_ = self._heuristic_h(X)
        Phi = self._kernel(_cdist(X, X))
        reg = max(self.regularization, 1e-8 * float(np.trace(Phi)) / max(n, 1))
        A = Phi + reg * np.eye(n)
        try:
            self.W_ = np.linalg.solve(A, Y)
        except np.linalg.LinAlgError:
            W, *_ = np.linalg.lstsq(A, Y, rcond=None)
            self.W_ = W
        return self

    def predict(self, Xq: np.ndarray) -> np.ndarray:
        if self.X_ is None or self.W_ is None:
            raise RuntimeError("RBFModel 尚未 fit")
        Xq = np.asarray(Xq, dtype=float)
        if Xq.ndim == 1:
            Xq = Xq.reshape(-1, 1)
        K = self._kernel(_cdist(Xq, self.X_))
        return K @ self.W_


# ---------------------------------------------------------------------------
# 便捷函数：把真实物理评估接入 NSGA-II（同转速、同噪音下风量最大化）
# ---------------------------------------------------------------------------
def _constraints_for_op(op, problem: ProblemSpec) -> List[Constraint]:
    """组装约束（覆盖占位阈值，仅复用其结构）。

    阈值覆盖：static_pressure -> op.design_pressure；
    sound_pressure_level_1m -> op.max_sound_level（None 则忽略该约束）；
    op.min_efficiency 非 None 时追加 efficiency >= min_efficiency。
    """
    from dataclasses import replace

    constraints: List[Constraint] = []
    for c in problem.constraints:
        if c.key == "static_pressure":
            thresh = float(op.design_pressure)
        elif c.key == "sound_pressure_level_1m":
            if op.max_sound_level is None:
                continue  # 不约束噪音
            thresh = float(op.max_sound_level)
        else:
            thresh = float(c.threshold)
        constraints.append(replace(c, threshold=thresh))
    if op.min_efficiency is not None:
        constraints.append(Constraint(
            "efficiency", float(op.min_efficiency), ">=", "效率≥最低效率"))
    return constraints


def _make_true_eval(base_fan, op, problem: ProblemSpec, mode: str = "max_flow"):
    """构造真实评估函数 true_eval(x_norm) -> (objectives, cv)。

    封装逻辑（NSGA-II 与 REINFORCE 共用，保证语义一致）：
    - mode="max_flow"：delivered_capacity 扫描流量求最大可送达 Q*，目标按 problem.objectives。
    - mode="fixed_point"：固定设计流量评估；目标[0] = "静压匹配"（最小化 |静压-目标|，
      越大越好 = −偏差），其后为 problem.objectives（如效率、噪音）；静压**不设硬门**，
      cv 只计噪音/效率违反。
    - 几何非法 / 异常：objectives=全零（最差）、cv=10.0 / +inf。
    """
    from . import performance as performance_module

    variables = problem.variables
    n_obj = len(problem.objectives) + (1 if mode == "fixed_point" else 0)
    constraints = _constraints_for_op(op, problem)

    def true_eval(x_norm: np.ndarray):
        x = decode_vector(np.asarray(x_norm, dtype=float), variables)
        fan = base_fan.from_vector(x, variables)
        if len(fan.validate()) > 0:
            return np.zeros(n_obj), 10.0
        try:
            if mode == "fixed_point":
                metrics = performance_module.evaluate_with_metrics(fan, op)
            else:
                _q_star, metrics, feasible = performance_module.delivered_capacity(fan, op)
        except Exception:
            return np.zeros(n_obj), float("inf")

        if mode == "fixed_point":
            if metrics is None:
                return np.zeros(n_obj), 10.0
            dp_s = metrics["static_pressure"]
            press_err = abs(dp_s - op.design_pressure) / max(op.design_pressure, 1e-9)
            objectives = np.array(
                [-press_err] + [o.sens(float(metrics.get(o.key, 0.0))) for o in problem.objectives],
                dtype=float)
            cv = 0.0
            if op.max_sound_level is not None:
                cv += max(0.0, (metrics["sound_pressure_level_1m"] - op.max_sound_level) / op.max_sound_level)
            if op.min_efficiency is not None:
                cv += max(0.0, (op.min_efficiency - metrics["efficiency"]) / op.min_efficiency)
            return objectives, float(cv)

        if metrics is None or not feasible:
            return np.zeros(n_obj), 10.0
        objectives = np.array(
            [o.sens(float(metrics.get(o.key, 0.0))) for o in problem.objectives],
            dtype=float)
        cv, _ = performance_module.violation(metrics, constraints)
        return objectives, float(cv)

    return true_eval


def run_optimization(base_fan, op, problem: ProblemSpec,
                     pop_size: int = 80, generations: int = 80,
                     use_surrogate: bool = False, seed: int = 0,
                     verbose: bool = True,
                     progress_cb: Optional[Callable] = None,
                     mode: str = "max_flow") -> OptimizationResult:
    """用真实性能评估做多目标优化（同转速、同噪音预算下风量最大化）。

    参数
    ----
    base_fan     : FanSpec 基准几何（from_vector 的模板）
    op           : OperatingPoint 工况（design_pressure / max_sound_level /
                   min_efficiency 作为约束阈值）
    problem      : ProblemSpec 变量/目标/约束定义
    pop_size     : 种群规模
    generations  : 迭代代数
    use_surrogate: 是否用 RBF 代理加速（启发式）
    seed         : 随机种子
    verbose      : 是否每 10 代打印进度
    progress_cb  : 可选进度回调 progress_cb(gen:int, feasible_count:int, best_f0:float)
                   （best_f0 为该代可行个体中目标 0 的最大值，UI 用于 st.progress）

    封装逻辑（每个候选几何）：
    1) base_fan.from_vector 解码得到 fan；
    2) fan.performance.delivered_capacity(fan, op) 扫描流量，找满足约束的最大 Q*；
       - 不可行：objectives=全零向量、cv=10.0；
       - 可行：objectives[i] = problem.objectives[i].sens(metrics[key])（越大越优）；
    3) cv 用 fan.performance.violation(metrics, 覆盖阈值后的约束) 计算。

    约束阈值覆盖：static_pressure -> op.design_pressure；
    sound_pressure_level_1m -> op.max_sound_level（None 则忽略）；
    op.min_efficiency 非 None 时追加 efficiency >= min_efficiency。
    """
    n_obj = len(problem.objectives) + (1 if mode == "fixed_point" else 0)
    true_eval = _make_true_eval(base_fan, op, problem, mode=mode)

    cache = {}

    if use_surrogate:
        rng2 = np.random.default_rng(seed + 1)
        rbf_obj = RBFModel(seed=seed + 1)
        rbf_cv = RBFModel(seed=seed + 2)
        fitted_n = 0

        def eval_fn(x_norm: np.ndarray):
            nonlocal fitted_n
            key = tuple(np.round(x_norm, 12))
            if key in cache:
                return cache[key]
            if len(cache) >= 30 and rng2.random() < 0.5:
                keys = list(cache.keys())
                if len(keys) != fitted_n:
                    try:
                        Xs = np.asarray(keys, dtype=float)
                        Ys_obj = np.asarray([cache[k][0] for k in keys], dtype=float)
                        Ys_cv = np.asarray(
                            [cache[k][1] for k in keys], dtype=float).reshape(-1, 1)
                        rbf_obj.fit(Xs, Ys_obj)
                        rbf_cv.fit(Xs, Ys_cv)
                        fitted_n = len(keys)
                    except Exception:
                        pass
                if fitted_n == len(keys):
                    try:
                        pred_o = _sanitize_objective(rbf_obj.predict(
                            np.asarray(x_norm).reshape(1, -1))[0], n_obj)
                        pred_c = _sanitize_cv(rbf_cv.predict(
                            np.asarray(x_norm).reshape(1, -1))[0, 0])
                    except Exception:
                        pred_o, pred_c = None, None
                    if pred_o is not None and np.all(np.isfinite(pred_o)) \
                            and np.isfinite(pred_c):
                        cache[key] = (pred_o, pred_c)
                        return pred_o, pred_c
            res = true_eval(x_norm)
            res = (_sanitize_objective(res[0], n_obj), _sanitize_cv(res[1]))
            cache[key] = res
            return res
    else:
        def eval_fn(x_norm: np.ndarray):
            key = tuple(np.round(x_norm, 12))
            if key in cache:
                return cache[key]
            res = true_eval(x_norm)
            res = (_sanitize_objective(res[0], n_obj), _sanitize_cv(res[1]))
            cache[key] = res
            return res

    opt_problem = problem
    if mode == "fixed_point":
        from dataclasses import replace
        opt_problem = replace(problem, objectives=[Objective("_pressure_error", True, "静压匹配")] + problem.objectives)
    opt = NSGA2(opt_problem, pop_size=pop_size, seed=seed)

    def progress(gen: int, pop_norm, pop_obj, pop_cv):
        f = np.asarray(pop_cv) <= _FEAS_TOL
        feasible_count = int(np.sum(f))
        best_f0 = None
        if bool(f.any()):
            best_f0 = float(np.max(np.asarray(pop_obj)[f, 0]))
        if progress_cb is not None:
            progress_cb(gen, feasible_count, best_f0)
        if verbose and gen % 10 == 0:
            print(f"[centrifugal-fan-optimizer] 代 {gen:3d} | "
                  f"可行 {feasible_count}/{len(pop_norm)} | best_f0={best_f0}")

    return opt.run(eval_fn, generations=generations, callback=progress)


# ---------------------------------------------------------------------------
# 强化学习优化器：REINFORCE 策略梯度（与 NSGA-II 并列）
# ---------------------------------------------------------------------------
def _rl_rewards(objectives: np.ndarray, cv: np.ndarray,
                weights: np.ndarray) -> np.ndarray:
    """把一代种群的目标向量与约束违反量折算为标量奖励。

    奖励 r = Σ_j w_j·norm(f_j) − λ·cv：
    - norm 用当前代种群的 min-max 归一化（目标统一为"越大越优"的 sens 方向）；
      某目标列跨度为 0 时该列归一化为 0；非有限目标值（NaN/-inf）压到极低有限值，
      避免 min-max 产生 NaN。
    - cv 为约束总违反量（可行 0），乘惩罚系数 λ；cv 为 +inf 时压到极大有限值。
    """
    obj = np.asarray(objectives, dtype=float)
    obj_safe = np.where(np.isfinite(obj), obj, -1e12)
    mins = obj_safe.min(axis=0)
    spans = obj_safe.max(axis=0) - mins
    norm = np.divide(
        obj_safe - mins, spans,
        out=np.zeros_like(obj_safe), where=spans > 0.0,
    )
    norm = np.clip(norm, 0.0, 1.0)
    cvv = np.asarray(cv, dtype=float)
    penalty = _RL_PENALTY * np.where(np.isfinite(cvv), cvv, 1e6)
    return (norm @ weights) - penalty


def run_rl_optimization(base_fan, op, problem: ProblemSpec,
                        pop_size: int = 24, generations: int = 80,
                        lr: float = 0.08, seed: int = 0,
                        verbose: bool = True,
                        progress_cb: Optional[Callable] = None,
                        mode: str = "max_flow") -> OptimizationResult:
    """用 REINFORCE 策略梯度做单目标（标量化）优化，与 NSGA-II 并列。

    算法（连续动作空间 = 归一化设计向量 x ∈ [0,1]^d）：
    - 策略为多元高斯 N(μ, diag(σ²))，μ 初始 0.5、σ 初始 0.2；
    - 每代采样 pop_size 个候选 x（clip 到 [0,1]，int 变量解码同 decode_vector 四舍五入）；
    - 对每个候选沿用与 ``run_optimization`` 相同的真实评估封装
      （delivered_capacity -> sens 方向目标；不可行给最差目标并与 cv 挂钩）；
    - 标量奖励 r = Σ w_i·norm(f_i) − λ·cv：权重 w 均等（各 1/n_obj）、
      norm 用当前代种群 min-max 归一化、cv 乘 λ（默认 10）；
    - REINFORCE 更新：baseline = 本代平均奖励，advantage = r − baseline（再按本代
      标准差归一化以稳定学习率），
        Δμ = lr·mean_i[ a_i·(x_i−μ)/σ² ]
        Δσ = lr·mean_i[ a_i·((x_i−μ)²−σ²)/σ³ ]
      μ clip 回 [0,1]，σ 加下限 0.05（上限 0.5）避免过早收敛 / 发散；
    - 每一代记录最优个体；结束时返回 OptimizationResult：
      population_x 存全部历史个体（实际变量空间），objectives 存 sens 方向目标，
      pareto_indices 用全体历史的非支配排序结果。

    参数
    ----
    base_fan    : FanSpec 基准几何（from_vector 的模板）
    op          : OperatingPoint 工况（design_pressure / max_sound_level / min_efficiency）
    problem     : ProblemSpec 变量/目标/约束定义
    pop_size    : 每代采样候选数
    generations : 迭代代数
    lr          : 学习率
    seed        : 随机种子
    verbose     : 是否每 20 代打印进度
    """
    variables = problem.variables
    n_obj = len(problem.objectives) + (1 if mode == "fixed_point" else 0)
    d = len(variables)
    if d == 0:
        raise ValueError("problem 至少需要一个变量")
    if n_obj == 0:
        raise ValueError("problem 至少需要一个目标（用于构造标量奖励）")

    rng = np.random.default_rng(seed)
    true_eval = _make_true_eval(base_fan, op, problem, mode=mode)

    # 等权：每个目标贡献 1/n_obj，使可行个体的奖励落在 [0,1] 区间。
    weights = np.full(n_obj, 1.0 / n_obj, dtype=float)

    mu = np.full(d, _RL_MU_INIT, dtype=float)
    sigma = np.full(d, _RL_SIGMA_INIT, dtype=float)

    all_x: List[np.ndarray] = []
    all_obj: List[np.ndarray] = []
    all_cv: List[float] = []
    history: List[dict] = []

    best_reward_so_far = -np.inf   # 历史累积最优奖励（单调不减，供学习曲线）
    best_flow_so_far = -np.inf     # 历史累积最优可行风量（绝对值，单调不减）

    for gen in range(int(generations)):
        # 采样一代候选（clip 回 [0,1]）
        X = np.clip(rng.normal(0.0, 1.0, (pop_size, d)) * sigma + mu, 0.0, 1.0)

        pop_obj = np.empty((pop_size, n_obj), dtype=float)
        pop_cv = np.empty(pop_size, dtype=float)
        for i in range(pop_size):
            raw_obj, raw_cv = true_eval(X[i])
            obj = _sanitize_objective(raw_obj, n_obj)
            cv = _sanitize_cv(raw_cv)
            pop_obj[i] = obj
            pop_cv[i] = cv
            all_x.append(decode_vector(X[i], variables))
            all_obj.append(obj)
            all_cv.append(cv)

        rewards = _rl_rewards(pop_obj, pop_cv, weights)
        baseline = float(rewards.mean())
        best_i = int(np.argmax(rewards))

        gen_best_reward = float(rewards[best_i])
        if gen_best_reward > best_reward_so_far:
            best_reward_so_far = gen_best_reward

        feas_mask = pop_cv <= _FEAS_TOL
        if bool(feas_mask.any()):
            gen_best_flow = float(np.max(pop_obj[feas_mask, 0]))
            if gen_best_flow > best_flow_so_far:
                best_flow_so_far = gen_best_flow

        history.append({
            "generation": int(gen),
            "best_reward": gen_best_reward,                 # 每代最优奖励（代内 min-max）
            "best_reward_so_far": float(best_reward_so_far),  # 历史最优奖励（单调不减）
            "best_objectives": [float(v) for v in pop_obj[best_i]],  # 每代最优目标（sens 方向）
            "best_flow": float(best_flow_so_far),           # 历史最优可行风量（单调不减）
            "mean_reward": baseline,
            "feasible_count": int(np.sum(feas_mask)),
        })

        if progress_cb is not None:
            progress_cb(int(gen), int(np.sum(feas_mask)), float(best_flow_so_far))

        if verbose and gen % 20 == 0:
            print(f"[centrifugal-fan-optimizer] RL 代 {gen:3d} | "
                  f"可行 {history[-1]['feasible_count']}/{pop_size} | "
                  f"best_reward={history[-1]['best_reward']:.4f} | "
                  f"σ_mean={float(sigma.mean()):.4f}")

        # REINFORCE：advantage 零中心（baseline）后再按本代标准差归一化，稳定 lr。
        adv = rewards - baseline
        std = float(adv.std())
        if std > 1e-8:
            adv = adv / std
        adv = np.clip(adv, -5.0, 5.0)

        # 对数概率梯度（在更新前参数 (μ, σ) 处求值）
        sig2 = sigma ** 2
        grad_mu = (X - mu) / sig2                      # ∂logπ/∂μ = (x−μ)/σ²
        grad_sigma = ((X - mu) ** 2 - sig2) / (sigma ** 3)  # ∂logπ/∂σ

        a = adv[:, None]
        mu = np.clip(mu + lr * np.mean(a * grad_mu, axis=0), 0.0, 1.0)
        sigma = np.clip(sigma + lr * np.mean(a * grad_sigma, axis=0),
                        _RL_SIGMA_MIN, _RL_SIGMA_MAX)

    # 组装结果（复用 OptimizationResult，语义与 NSGA-II 一致）
    AX = np.asarray(all_x, dtype=float)
    AO = np.asarray(all_obj, dtype=float)
    AC = np.asarray(all_cv, dtype=float)
    pareto: List[int] = []
    if AO.shape[0] > 0:
        feas_all = AC <= _FEAS_TOL
        scope = feas_all if bool(feas_all.any()) else np.ones(AO.shape[0], dtype=bool)
        s_idx = np.nonzero(scope)[0]
        fronts_all = non_dominated_sort(AO[s_idx])
        if fronts_all:
            pareto = [int(s_idx[i]) for i in np.asarray(fronts_all[0], dtype=int)]
    return OptimizationResult(AX, AO, AC, pareto, history, problem)


__all__ = [
    "decode_vector",
    "non_dominated_sort",
    "crowding_distance",
    "OptimizationResult",
    "NSGA2",
    "RBFModel",
    "run_optimization",
    "run_rl_optimization",
]