"""core.py 契约的单元测试（numpy only）。"""
import math
import numpy as np

from fan.core import (
    FanSpec, OperatingPoint, PerformanceResult, BladeCurve,
    VariableSpec, Objective, Constraint, ProblemSpec,
    DEFAULT_VARIABLES, DEFAULT_OBJECTIVES, DEFAULT_CONSTRAINTS,
    tip_speed, blade_pass_frequency, impeller_sketch, CURVE_TYPES,
)


def test_fan_validate_ok():
    assert FanSpec().validate() == []


def test_fan_validate_errors():
    bad = FanSpec(outer_diameter=0.05, inner_diameter=0.06)  # 外径小于内径
    assert len(bad.validate()) > 0
    bad2 = FanSpec(blade_count=2)
    assert any("叶片数" in e for e in bad2.validate())


def test_vector_roundtrip():
    f = FanSpec(blade_count=7, outlet_angle=50.0)
    v = f.to_vector(DEFAULT_VARIABLES)
    f2 = f.from_vector(v, DEFAULT_VARIABLES)
    assert f2.blade_count == 7
    assert abs(f2.outlet_angle - 50.0) < 1e-9
    # int 变量四舍五入（blade_count 是 index 4）
    v[4] = 11.4
    f3 = f.from_vector(v, DEFAULT_VARIABLES)
    assert f3.blade_count == 11
    # categorical 变量映射（curve_type 是 index 8，options=(arc,log_spiral,bezier,c,s)）
    v[8] = 3.2
    f4 = f.from_vector(v, DEFAULT_VARIABLES)
    assert f4.curve_type == "c"


def test_objective_direction():
    o_max = Objective("flow_rate", maximize=True)
    o_min = Objective("noise", maximize=False)
    assert o_max.sens(0.5) == 0.5
    assert o_min.sens(0.5) == -0.5


def test_constraint_violation():
    c = Constraint("static_pressure", 80.0, ">=")
    assert c.violation(100.0) <= 0
    assert c.violation(50.0) > 0
    c2 = Constraint("noise", 55.0, "<=")
    assert c2.violation(60.0) > 0
    assert c2.violation(50.0) <= 0


def test_derived_quantities():
    f = FanSpec(outer_diameter=0.12)
    op = OperatingPoint(rotational_speed=3000.0)
    u2 = tip_speed(f, op)
    assert abs(u2 - math.pi * 0.12 * 3000 / 60) < 1e-9
    bpf = blade_pass_frequency(f, op)
    assert abs(bpf - 11 * 3000 / 60) < 1e-9
    inner, outer, vol = impeller_sketch(f)
    assert inner.shape[1] == 2 and outer.shape[1] == 2


def test_defaults_shape():
    assert len(DEFAULT_VARIABLES) >= 5
    assert len(DEFAULT_OBJECTIVES) >= 2
    assert len(DEFAULT_CONSTRAINTS) >= 1
    assert all(isinstance(v, VariableSpec) for v in DEFAULT_VARIABLES)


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
    print(f"\n{ok}/{len(fns)} tests passed")
    if ok != len(fns):
        raise SystemExit(1)