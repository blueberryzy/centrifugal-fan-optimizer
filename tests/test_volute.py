"""蜗壳（对数螺旋）与集流器（进风口）几何建模的测试。"""
import numpy as np

from fan.core import FanSpec
from fan import geometry
from fan import viz


def test_build_volute_no_nan_and_monotonic():
    f = FanSpec()
    v = geometry.build_volute(f)
    pts = v["points"]
    assert pts.ndim == 2 and pts.shape[1] == 2
    assert not np.isnan(pts).any()
    r = np.hypot(pts[:, 0], pts[:, 1])
    assert np.all(np.diff(r) > 0), "蜗壳半径应单调递增"


def test_build_volute_radius_bounds():
    f = FanSpec()
    v = geometry.build_volute(f)
    pts = v["points"]
    r = np.hypot(pts[:, 0], pts[:, 1])
    # r[0] ≈ D2/2 + cut_off_gap
    assert abs(r[0] - (f.outer_diameter / 2 + f.cut_off_gap)) < 1e-9
    assert abs(v["r_start"] - (f.outer_diameter / 2 + f.cut_off_gap)) < 1e-9
    # 末点半径 > 首点半径
    assert v["r_end"] > v["r_start"]
    assert r[-1] > r[0]
    # 末点半径与 r_end 一致（对数螺旋恰好卷到目标出口半径）
    assert abs(r[-1] - v["r_end"]) < 1e-9


def test_build_volute_metrics():
    f = FanSpec()
    v = geometry.build_volute(f)
    for k in ("points", "cutoff", "r_start", "r_end", "tongue_angle_deg", "area_ratio"):
        assert k in v, k
    assert 3.0 <= v["area_ratio"] <= 6.0

    m = geometry.volute_metrics(f)
    assert m["area_ratio"] == v["area_ratio"]
    assert m["exit_area"] > 0
    assert m["tongue_radius"] > 0
    assert m["expansion_angle_deg"] > 0


def test_build_inlet_sane():
    f = FanSpec()
    d = geometry.build_inlet(f)
    curve = d["curve"]
    assert curve.ndim == 2 and curve.shape[1] == 2
    assert not np.isnan(curve).any()
    z = curve[:, 1]
    r = curve[:, 0]
    # z 从 0 到某正值
    assert abs(z[0]) < 1e-9
    assert z[-1] > 0
    # 入口半径 ≈ 内径/2，且钟形口向外渐扩
    assert abs(r[0] - f.inner_diameter / 2) < 1e-9
    assert r[-1] > r[0]
    assert d["r_mouth"] > d["r_in"]


def test_volute_svg_structure():
    f = FanSpec()
    s = viz.volute_svg(f)
    assert "<svg" in s
    assert ("<polyline" in s) or ("<path" in s)
    # 关键元素：蜗壳螺旋线、舌部标记、进风口圆
    assert "<polyline" in s
    assert "舌部" in s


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
    print(f"\n{ok}/{len(fns)} volute tests passed")
    if ok != len(fns):
        raise SystemExit(1)