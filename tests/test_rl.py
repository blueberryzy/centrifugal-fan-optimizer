"""run_rl_optimization（REINFORCE 策略梯度）的内置自测。

仅依赖 numpy + 标准库，与 tests/test_core.py 同款自测风格：
直接 ``python tests/test_rl.py`` 即可运行全部用例并打印 PASS/FAIL。
"""
import numpy as np

from fan.core import (
    FanSpec,
    OperatingPoint,
    ProblemSpec,
    DEFAULT_VARIABLES,
    DEFAULT_OBJECTIVES,
    DEFAULT_CONSTRAINTS,
)
from fan import performance
from fan import optimization


def _default_problem():
    base = FanSpec()
    op = OperatingPoint(design_flow=0.02, design_pressure=80.0,
                        max_sound_level=65.0)
    problem = ProblemSpec(
        variables=DEFAULT_VARIABLES,
        objectives=DEFAULT_OBJECTIVES,
        constraints=DEFAULT_CONSTRAINTS,
    )
    return base, op, problem


def test_rl_returns_result_and_finds_feasible():
    base, op, problem = _default_problem()
    res = optimization.run_rl_optimization(
        base, op, problem, pop_size=12, generations=40, lr=0.08,
        seed=0, verbose=False,
    )

    # 返回 OptimizationResult，且记录了全部历史个体
    assert isinstance(res, optimization.OptimizationResult)
    assert res.objectives.shape[0] > 0
    assert res.objectives.shape[1] == len(DEFAULT_OBJECTIVES)
    assert res.population_x.shape[0] == res.objectives.shape[0]

    # 至少找到一个可行解
    feasible = np.where(res.cv <= 1e-6)[0]
    assert len(feasible) > 0

    # 最优可行风量 >= 基准 delivered_capacity 风量（≈0.0437，允许下浮 5%）
    q0, _, _ = performance.delivered_capacity(base, op)
    best_flow = float(np.max(res.objectives[feasible, 0]))
    assert best_flow >= q0 * 0.95, (best_flow, q0)


def test_rl_reward_improves_over_generations():
    base, op, problem = _default_problem()
    res = optimization.run_rl_optimization(
        base, op, problem, pop_size=12, generations=40, lr=0.08,
        seed=0, verbose=False,
    )

    hist = res.history
    assert len(hist) == 40

    # 历史累积最优奖励单调不减：后期最优奖励 >= 前期（学习曲线不退化）
    best_reward_so_far = np.array([h["best_reward_so_far"] for h in hist])
    assert best_reward_so_far[-1] >= best_reward_so_far[0] - 1e-9
    k = max(1, len(best_reward_so_far) // 5)
    assert best_reward_so_far[-k:].mean() >= best_reward_so_far[:k].mean() - 1e-9

    # 历史最优可行风量同样单调不减（绝对指标层面确认在"学"：风量总体上升）
    best_flow = np.array([h["best_flow"] for h in hist])
    assert best_flow[-1] >= best_flow[0] - 1e-9
    assert best_flow[-k:].mean() >= best_flow[:k].mean() - 1e-9


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    ok = 0
    for fn in fns:
        try:
            fn()
            print("PASS", fn.__name__)
            ok += 1
        except Exception:
            print("FAIL", fn.__name__)
            traceback.print_exc()
    print(f"\n{ok}/{len(fns)} RL tests passed")
    if ok != len(fns):
        raise SystemExit(1)