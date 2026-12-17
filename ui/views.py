"""ui/views.py —— 界面纯逻辑层（不依赖 streamlit，便于单元测试）。

本模块把 Streamlit 界面底层所需的业务逻辑抽取为纯函数：
- 由界面参数 dict 构造数据契约对象（FanSpec / OperatingPoint / ProblemSpec）
- 运行单次性能评估（返回指标 + 叶型 SVG）
- 运行优化（返回 OptimizationResult，并附带重建后的 Pareto 解）

单位约定与 fan.core 完全一致（SI）：
- 长度 m、角度 deg、转速 rpm、流量 m^3/s、压力 Pa、功率 W、声级 dB
- 界面层（app.py）负责把 mm、m^3/h、% 等用户友好单位换算为 SI 后传入。

本模块只做「薄封装」，隔离界面与物理实现，便于在不启动 Streamlit 的
情况下对 build_* / run_* 函数做单元测试。
"""
from __future__ import annotations

import inspect
import math
from dataclasses import replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# —— 只有 core 是「轻」依赖（仅 numpy），保证 build_* 可独立测试 ——
from fan.core import (
    CURVE_ARC,
    CURVE_BEZIER,
    CURVE_LOG_SPIRAL,
    DEFAULT_VARIABLES,
    RHO_AIR,
    MU_AIR,
    Constraint,
    FanSpec,
    OperatingPoint,
    Objective,
    ProblemSpec,
    VariableSpec,
)

# ---------------------------------------------------------------------------
# 界面目标多选标签 <-> 指标键 的映射（供 multiselect 与 build_problem 共用）
# ---------------------------------------------------------------------------
OBJECTIVE_OPTIONS: Dict[str, Tuple[str, bool]] = {
    "风量最大化": ("flow_rate", True),
    "效率最大化": ("efficiency", True),
    "噪音最小化": ("sound_pressure_level_1m", False),
}

# 指标键 -> (标签, 是否最大化)，用于反向解析
_OBJECTIVE_BY_KEY: Dict[str, Tuple[str, bool]] = {
    key: (label, maximize) for label, (key, maximize) in OBJECTIVE_OPTIONS.items()
}


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _num(params: dict, key: str, default: float) -> float:
    """取数值参数；缺省或 None 时回退到默认值。"""
    v = params.get(key, default)
    if v is None:
        return float(default)
    return float(v)


def _opt_float(params: dict, key: str) -> Optional[float]:
    """取可选数值参数；缺省或 None 时返回 None（表示「不约束」）。"""
    v = params.get(key)
    if v is None or v == "":
        return None
    return float(v)


def _resolve_objective(item: str) -> Tuple[str, bool]:
    """把界面标签（或指标键）解析为 (指标键, 是否最大化)。"""
    n = str(item).strip()
    if n in OBJECTIVE_OPTIONS:
        return OBJECTIVE_OPTIONS[n]
    if n in _OBJECTIVE_BY_KEY:
        return n, _OBJECTIVE_BY_KEY[n][1]
    raise ValueError(f"未知优化目标：{item!r}，可选 {list(OBJECTIVE_OPTIONS)}")


# ---------------------------------------------------------------------------
# 由参数 dict 构造数据契约对象
# ---------------------------------------------------------------------------
def build_fan(params: dict) -> FanSpec:
    """由界面参数字典构造 FanSpec（长度单位：米）。"""
    return FanSpec(
        outer_diameter=_num(params, "outer_diameter", 0.120),
        inner_diameter=_num(params, "inner_diameter", 0.060),
        blade_width=_num(params, "blade_width", 0.025),
        blade_count=int(round(_num(params, "blade_count", 11))),
        inlet_angle=_num(params, "inlet_angle", 30.0),
        outlet_angle=_num(params, "outlet_angle", 62.0),
        blade_thickness=_num(params, "blade_thickness", 0.0012),
        curve_type=str(params.get("curve_type", CURVE_ARC)),
        twist_angle=_num(params, "twist_angle", 0.0),
        volute_width=_num(params, "volute_width", 0.032),
        cut_off_gap=_num(params, "cut_off_gap", 0.006),
    )


def build_op(params: dict) -> OperatingPoint:
    """由界面参数字典构造 OperatingPoint（流量 m^3/s、压力 Pa、转速 rpm）。

    max_sound_level / min_efficiency 为 None 表示对应约束不启用；
    这两个预算与 build_problem 的约束一一对应（见 run_optimize 的说明）。
    """
    return OperatingPoint(
        design_flow=_num(params, "design_flow", 0.020),
        design_pressure=_num(params, "design_pressure", 80.0),
        rotational_speed=_num(params, "rotational_speed", 3000.0),
        rho=_num(params, "rho", RHO_AIR),
        mu=_num(params, "mu", MU_AIR),
        max_sound_level=_opt_float(params, "noise_budget"),
        min_efficiency=_opt_float(params, "min_efficiency"),
    )


def build_variables(params: dict) -> List[VariableSpec]:
    """构造优化变量列表；支持 params["var_bounds"]（dict: name -> (low, high)，SI）覆盖边界。"""
    var_bounds = params.get("var_bounds") or {}
    variables = []
    for v in DEFAULT_VARIABLES:
        if v.name in var_bounds:
            lo, hi = var_bounds[v.name]
            variables.append(VariableSpec(v.name, float(lo), float(hi), v.vtype, v.unit))
        else:
            variables.append(v)
    return variables


def build_problem(params: dict) -> ProblemSpec:
    """根据勾选的目标与约束动态生成 ProblemSpec。

    参数约定
    --------
    - objectives:          界面标签列表，如 ["风量最大化", "效率最大化"]（或指标键）
    - min_static_pressure: 最低静压 Pa（>= 约束；缺省时取 design_pressure）
    - noise_budget:        噪音预算 dBA（<= 约束；None 表示不约束）
    - min_efficiency:      最低效率（0~1 小数；>= 约束；None 表示不约束）
    - variables:           可选，覆盖默认优化变量（默认 DEFAULT_VARIABLES）
    - var_bounds:          可选 dict(name -> (low, high))，覆盖各变量 min/max 边界

    说明
    ----
    这里生成的是「语义完整」的约束集合（含真实阈值），便于单独测试；
    fan.optimization.run_optimization 内部会以 op.design_pressure /
    op.max_sound_level / op.min_efficiency 覆盖/追加同名约束，二者阈值一致，
    因此在 run_optimize 中已做去重处理，不会重复计数。
    """
    problem = ProblemSpec()

    # 优化变量（可带自定义边界）
    problem.variables = list(params.get("variables") or build_variables(params))

    # 优化目标（多选）
    selected = params.get("objectives") or []
    for item in selected:
        key, maximize = _resolve_objective(item)
        label = _OBJECTIVE_BY_KEY.get(key, (key, maximize))[0]
        problem.objectives.append(Objective(key, maximize=maximize, label=label))
    if not problem.objectives:
        raise ValueError("至少选择一个优化目标")

    # 约束：最低静压（默认等于设计静压）
    min_sp = _opt_float(params, "min_static_pressure")
    if min_sp is None:
        min_sp = _num(params, "design_pressure", 80.0)
    problem.constraints.append(Constraint("static_pressure", min_sp, ">=", "静压≥设计值"))

    # 约束：噪音预算（None 表示忽略）
    noise_budget = _opt_float(params, "noise_budget")
    if noise_budget is not None:
        problem.constraints.append(
            Constraint("sound_pressure_level_1m", noise_budget, "<=", "噪音≤预算")
        )

    # 约束：最低效率（None 表示忽略）
    min_eff = _opt_float(params, "min_efficiency")
    if min_eff is not None:
        problem.constraints.append(
            Constraint("efficiency", min_eff, ">=", "效率≥下限")
        )

    return problem


# ---------------------------------------------------------------------------
# 叶型几何量（弦长 / 稠度 / 内外径比）与 SVG 渲染
# ---------------------------------------------------------------------------
def _blade_chord(fan: FanSpec) -> float:
    """叶型弦长 [m]。优先用 fan.geometry.build_blade 离散点求首末端直线距离。"""
    try:
        from fan.geometry import build_blade

        curve = build_blade(fan, n_points=200)
        pts = curve.points
        if pts is not None and len(pts) >= 2:
            dx = float(pts[-1][0] - pts[0][0])
            dy = float(pts[-1][1] - pts[0][1])
            return math.hypot(dx, dy)
    except Exception:
        pass
    # 回退：以内、外半径之差作为弦长下限
    return float((fan.outer_diameter - fan.inner_diameter) / 2.0)


def geometry_quantities(fan: FanSpec) -> Dict[str, float]:
    """返回关键几何量：弦长、稠度、内外径比、平均半径。"""
    r1 = fan.inner_diameter / 2.0
    r2 = fan.outer_diameter / 2.0
    r_mid = (r1 + r2) / 2.0
    chord = _blade_chord(fan)
    solidity = (fan.blade_count * chord) / (2.0 * math.pi * r_mid) if r_mid > 0 else 0.0
    ratio = (fan.inner_diameter / fan.outer_diameter) if fan.outer_diameter > 0 else 0.0
    return {
        "chord": chord,
        "solidity": solidity,
        "diameter_ratio": ratio,
        "mean_radius": r_mid,
    }


def render_blade_svg(fan: FanSpec) -> str:
    """用 fan.viz.blade_svg 渲染叶型 SVG；不可用时返回空字符串。"""
    try:
        from fan import viz as _viz
    except Exception:
        return ""
    if _viz is None or not hasattr(_viz, "blade_svg"):
        return ""
    try:
        return str(_viz.blade_svg(fan))
    except Exception:
        return ""


def render_curve_svg(flows: Sequence[float],
                     ys: Sequence[Tuple[str, Sequence[float]]]) -> str:
    """用 fan.viz.curve_svg 渲染性能曲线 SVG；不可用时返回空字符串。

    ys: [(label, values), ...] 若干条同横坐标曲线。
    """
    try:
        import numpy as np
        from fan import viz as _viz
    except Exception:
        return ""
    if _viz is None or not hasattr(_viz, "curve_svg"):
        return ""
    try:
        x = np.asarray(flows, dtype=float)
        ys_arr = [(str(label), np.asarray(vals, dtype=float)) for label, vals in ys]
        return str(
            _viz.curve_svg(
                x,
                ys_arr,
                x_label="流量 Q (m³/s)",
                y_label="数值",
                title="性能特性曲线",
            )
        )
    except Exception:
        return ""


def render_pareto_svg(solutions: Sequence[dict], objective_labels: Sequence[str]) -> str:
    """用 fan.viz.pareto_svg 渲染 Pareto 前沿（前两个目标）。不可用时返回空串。"""
    labels = list(objective_labels)
    if len(labels) < 2:
        return ""
    keys: List[str] = []
    maxs: List[bool] = []
    for lab in labels[:2]:
        key, mx = OBJECTIVE_OPTIONS.get(lab, (lab, True))
        keys.append(key)
        maxs.append(mx)
    try:
        import numpy as np
        from fan import viz as _viz
    except Exception:
        return ""
    fn = getattr(_viz, "pareto_svg", None)
    if fn is None:
        return ""
    pts = np.array(
        [
            [float(s["metrics"].get(keys[0], 0.0)), float(s["metrics"].get(keys[1], 0.0))]
            for s in solutions
        ],
        dtype=float,
    )
    if pts.shape[0] == 0:
        return ""
    try:
        return str(fn(pts, labels[0], labels[1], maximize_x=maxs[0], maximize_y=maxs[1]))
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# 单次评估 & 性能曲线
# ---------------------------------------------------------------------------
def run_design(params: dict) -> dict:
    """构造几何/工况 -> 运行一次评估，返回指标 + 几何量 + 叶型 SVG。

    返回
    ----
    {
        "fan": FanSpec, "op": OperatingPoint,
        "metrics": dict,          # PerformanceResult.as_metrics() + 分项
        "geometry": dict,         # 弦长/稠度/内外径比/平均半径
        "blade_svg": str,
    }
    """
    fan = build_fan(params)
    op = build_op(params)

    errs = fan.validate()
    if errs:
        raise ValueError("；".join(errs))

    from fan.performance import evaluate

    perf = evaluate(fan, op)
    metrics = perf.as_metrics()
    metrics["valid"] = True
    for k, v in perf.detail.items():
        if isinstance(v, (int, float)) and k not in metrics:
            metrics[k] = float(v)

    return {
        "fan": fan,
        "op": op,
        "metrics": metrics,
        "geometry": geometry_quantities(fan),
        "blade_svg": render_blade_svg(fan),
    }


def perf_curve_data(params: dict, n_points: int = 30) -> dict:
    """生成性能曲线数据（流量 0.3Q ~ 1.5Q 区间）。

    返回
    ----
    {"flows", "total_pressure", "static_pressure", "power", "efficiency",
     "fan", "op"}
    """
    fan = build_fan(params)
    op = build_op(params)
    errs = fan.validate()
    if errs:
        raise ValueError("；".join(errs))

    from fan.aerodynamics import perf_curve

    q = op.design_flow
    flows = [q * (0.3 + 1.2 * i / (n_points - 1)) for i in range(n_points)]
    data = perf_curve(fan, op, flows)
    return {
        "flows": list(data["flows"]),
        "total_pressure": list(data["total_pressure"]),
        "static_pressure": list(data["static_pressure"]),
        "power": list(data["power"]),
        "efficiency": list(data["efficiency"]),
        "fan": fan,
        "op": op,
    }


# ---------------------------------------------------------------------------
# 优化
# ---------------------------------------------------------------------------
def _rebuild_pareto_solutions(base_fan: FanSpec, op: OperatingPoint,
                              result) -> List[dict]:
    """用 base_fan + 优化变量向量重建 Pareto 前沿解，并重新评估指标。

    与优化器保持一致：优先用 fan.performance.delivered_capacity 求同转速、
    同约束下的最大可送达流量 Q*（其 metrics 中 flow_rate 即 Q*）；若该
    接口不存在，则回退到 evaluate 在设计流量点的评估。

    返回 [{"fan": FanSpec, "metrics": dict, "cv": float, "feasible": bool}, ...]
    """
    from fan import performance as perf_mod

    problem = getattr(result, "problem", None)
    variables = problem.variables if problem is not None else None
    indices = getattr(result, "pareto_indices", None)
    pop_x = getattr(result, "population_x", None)
    cv = getattr(result, "cv", None)

    solutions: List[dict] = []
    if indices is None or pop_x is None or variables is None:
        return solutions

    has_capacity = hasattr(perf_mod, "delivered_capacity")
    for idx in indices:
        try:
            fan = base_fan.from_vector(pop_x[idx], variables)
        except Exception:
            continue
        metrics: dict = {}
        if has_capacity:
            try:
                _q, m, _feasible = perf_mod.delivered_capacity(fan, op)
                if m is not None:
                    metrics = dict(m)
                    metrics["feasible"] = bool(_feasible) and len(fan.validate()) == 0
            except Exception:
                metrics = {}
        if not metrics:
            try:
                p = perf_mod.evaluate(fan, op)
                metrics = p.as_metrics()
                metrics["valid"] = len(fan.validate()) == 0
            except Exception:
                metrics = {}
        c = float(cv[idx]) if cv is not None else 0.0
        solutions.append(
            {"fan": fan, "metrics": metrics, "cv": c, "feasible": c <= 1e-9}
        )
    return solutions


def run_optimize(params: dict, progress_cb: Optional[Callable[[dict], None]] = None,
                 method: str = "nsga2", mode: str = "max_flow"):
    """运行优化，返回 fan.optimization.run_optimization 的结果对象。

    返回的 OptimizationResult 上会附加一个 ``solutions`` 属性（list[dict]，
    每项含 fan/metrics/cv/feasible），供界面层直接绘制 Pareto 前沿与对比表。

    progress_cb(dict) 在每代结束时被调用（若 fan.optimization 支持该回调），
    dict 含 generation / total_generations 等进度信息。
    """
    fan0 = build_fan(params)
    op = build_op(params)
    problem = build_problem(params)

    pop_size = int(round(_num(params, "pop_size", 40)))
    generations = int(round(_num(params, "generations", 40)))
    # UI 用「是否使用 RBF 代理」语义，映射到 run_optimization 的 use_surrogate
    use_surrogate = bool(params.get("use_rbf", params.get("use_surrogate", True)))
    seed_raw = params.get("seed")
    seed = None if seed_raw is None else int(seed_raw)

    # 效率约束已在 build_problem 中写入（含真实阈值）；run_optimization 又会
    # 从 op.min_efficiency 追加一条，为避免重复计数，这里把 op 的效率预算置空。
    op_for_opt = replace(op, min_efficiency=None)

    from fan import optimization as opt

    if method == "rl":
        fn = getattr(opt, "run_rl_optimization", None)
        if fn is None:
            raise RuntimeError("fan.optimization 缺少 run_rl_optimization 函数")
        kwargs = dict(pop_size=pop_size, generations=generations, seed=seed, verbose=False, mode=mode)
        if progress_cb is not None:
            kwargs["progress_cb"] = progress_cb
        result = fn(fan0, op_for_opt, problem, **kwargs)
    else:
        fn = getattr(opt, "run_optimization", None)
        if fn is None:
            raise RuntimeError("fan.optimization 缺少 run_optimization 函数")
        kwargs = dict(
            pop_size=pop_size,
            generations=generations,
            use_surrogate=use_surrogate,
            seed=seed,
            verbose=False,
            mode=mode,
        )
        if progress_cb is not None:
            try:
                sig = inspect.signature(fn).parameters
                for name in ("progress_cb", "callback"):
                    if name in sig:
                        kwargs[name] = progress_cb
                        break
            except (TypeError, ValueError):
                pass
        result = fn(fan0, op_for_opt, problem, **kwargs)

    result.solutions = _rebuild_pareto_solutions(fan0, op, result)
    return result


def _as_solution_pair(item) -> Tuple[Optional[FanSpec], dict]:
    """把一个「解」归一化为 (FanSpec, metrics) 对；无法识别时返回 (None, {})。"""
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        fan = item[0] if isinstance(item[0], FanSpec) else None
        metrics = item[1] if isinstance(item[1], dict) else {}
        return fan, metrics
    fan = getattr(item, "fan", None)
    metrics = getattr(item, "metrics", None)
    if isinstance(fan, FanSpec):
        return fan, metrics if isinstance(metrics, dict) else {}
    fan = getattr(item, "phenotype", getattr(item, "design", getattr(item, "spec", None)))
    if isinstance(fan, FanSpec):
        m = getattr(item, "metrics", None)
        return fan, m if isinstance(m, dict) else {}
    return None, {}


def pareto_solutions(result) -> List[dict]:
    """从优化结果中提取 Pareto 前沿解列表。

    优先读取 run_optimize 附加的 ``result.solutions``；否则尝试常见属性名。
    返回 [{"fan": FanSpec, "metrics": dict, ...}, ...]。
    """
    sols = getattr(result, "solutions", None)
    if sols:
        out = [s for s in sols if isinstance(s, dict) and isinstance(s.get("fan"), FanSpec)]
        if out:
            return out
    for attr in ("pareto_front", "pareto_set", "pareto", "front"):
        fronts = getattr(result, attr, None)
        if fronts is None:
            continue
        out = []
        for item in fronts:
            fan, metrics = _as_solution_pair(item)
            if fan is not None:
                out.append({"fan": fan, "metrics": metrics, "cv": 0.0, "feasible": True})
        if out:
            return out
    return []


def pareto_metrics(result) -> List[dict]:
    """从优化结果中提取 Pareto 前沿指标列表（用于表格/绘图）。"""
    return [dict(s["metrics"]) for s in pareto_solutions(result)]


def export_blade_surfaces(params: dict, kind: str = "step",
                          n_span: int = 9, n_points: int = 101) -> bytes:
    """生成单叶片的 STEP/STL/CSV 文件内容（bytes，供 st.download_button 下载）。

    kind: "step"（.stp, AP214 曲面壳）、"stl"（.stl, 二元 STL）、"csv"（.csv, 参数+点云）。
    """
    import os

    fan = build_fan(params)
    errs = fan.validate()
    if errs:
        raise ValueError("；".join(errs))

    from fan.geometry import build_blade_3d
    from fan.step_export import export_fan_step, export_fan_stl, export_csv

    b3d = build_blade_3d(fan, n_span=n_span, n_points=n_points)
    ext = {"step": "stp", "stl": "stl", "csv": "csv"}.get(kind, "stp")
    path = os.path.join(os.getcwd(), f"_ui_export.{ext}")
    try:
        if kind == "step":
            export_fan_step(fan, path, n_span=n_span, n_points=n_points)
        elif kind == "stl":
            export_fan_stl(fan, path, n_span=n_span, n_points=n_points, binary=True)
        else:
            export_csv(fan, path, n_span=n_span, n_points=n_points)
        with open(path, "rb") as f:
            return f.read()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def export_openfoam_zip(params: dict, n_span: int = 5, n_points: int = 61) -> bytes:
    """生成 OpenFOAM 案例目录并打包为 zip（供 st.download_button 下载）。"""
    import os
    import shutil

    fan = build_fan(params)
    errs = fan.validate()
    if errs:
        raise ValueError("；".join(errs))

    from fan.cfd_export import export_openfoam_case

    base = os.path.join(os.getcwd(), "_ui_of_case")
    if os.path.isdir(base):
        shutil.rmtree(base, ignore_errors=True)
    try:
        export_openfoam_case(fan, base, n_span=n_span, n_points=n_points)
        zip_path = shutil.make_archive(base, "zip", root_dir=base)
        with open(zip_path, "rb") as f:
            return f.read()
    finally:
        shutil.rmtree(base, ignore_errors=True)
        for p in (base + ".zip",):
            try:
                os.remove(p)
            except OSError:
                pass


__all__ = [
    "OBJECTIVE_OPTIONS",
    "build_fan",
    "build_op",
    "build_problem",
    "run_design",
    "run_optimize",
    "perf_curve_data",
    "geometry_quantities",
    "render_blade_svg",
    "render_curve_svg",
    "render_pareto_svg",
    "pareto_solutions",
    "pareto_metrics",
    "export_blade_surfaces",
    "export_openfoam_zip",
]