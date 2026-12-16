"""端到端集成测试：在全部模块就绪后运行。"""
import numpy as np

from fan.core import (
    FanSpec, OperatingPoint, ProblemSpec,
    DEFAULT_VARIABLES, DEFAULT_OBJECTIVES, DEFAULT_CONSTRAINTS,
)
from fan import performance
from fan import geometry
from fan import aerodynamics
from fan import acoustics
from fan import optimization


def test_evaluate_sane():
    f = FanSpec()
    op = OperatingPoint()
    perf = performance.evaluate(f, op)
    assert perf.total_pressure > 0
    assert perf.flow_rate > 0
    assert 0 < perf.efficiency < 1
    assert 30 < perf.sound_pressure_level_1m < 90
    assert perf.bpf_hz > 0
    assert not any(np.isnan(v) for v in perf.as_metrics().values())


def test_geometry_shapes():
    f = FanSpec()
    blade = geometry.build_blade(f)
    assert blade.points.shape[1] == 2
    r = blade.radius
    assert r[0] >= f.inner_diameter / 2 - 1e-9
    assert abs(r[-1] - f.outer_diameter / 2) < 1e-6
    for ct in ("arc", "log_spiral", "bezier"):
        b = geometry.build_blade(FanSpec(curve_type=ct))
        assert not np.isnan(b.points).any(), ct
    imp = geometry.build_impeller(f)
    assert len(imp) == f.blade_count


def test_perf_curve_shape():
    f = FanSpec()
    op = OperatingPoint()
    flows = np.linspace(0.001, 0.04, 20)
    c = aerodynamics.perf_curve(f, op, flows)
    assert len(c["flows"]) == len(flows)
    assert np.all(c["total_pressure"] >= 0)


def test_optimization_runs():
    base = FanSpec()
    op = OperatingPoint(design_flow=0.02, design_pressure=80.0,
                        rotational_speed=3000.0, max_sound_level=65.0)
    problem = ProblemSpec(
        variables=DEFAULT_VARIABLES,
        objectives=DEFAULT_OBJECTIVES,
        constraints=DEFAULT_CONSTRAINTS,
    )
    res = optimization.run_optimization(
        base, op, problem, pop_size=40, generations=30, use_surrogate=False,
        seed=42, verbose=False,
    )
    assert len(res.pareto_indices) > 0
    assert res.objectives.shape[1] == len(DEFAULT_OBJECTIVES)
    # 最优可行解满足约束（若存在可行解）
    feasible = np.where(res.cv <= 1e-6)[0]
    assert len(feasible) > 0
    # 至少有一个方案风量不劣于基准
    base_flow = performance.evaluate(base, op).flow_rate
    best_i = int(np.argmax(res.objectives[:, 0]))
    assert res.objectives[best_i, 0] >= base_flow - 1e-6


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
    print(f"\n{ok}/{len(fns)} integration tests passed")
    if ok != len(fns):
        raise SystemExit(1)