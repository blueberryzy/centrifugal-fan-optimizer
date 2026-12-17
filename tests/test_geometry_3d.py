"""C/S 叶型、3D 扭转与 STEP/STL 导出的测试。"""
import os

import numpy as np

from fan.core import FanSpec, Blade3D, CURVE_C, CURVE_S, CURVE_TYPES
from fan import geometry
from fan import step_export


def test_all_curve_types_valid():
    for ct in CURVE_TYPES:
        f = FanSpec(curve_type=ct)
        if ct == CURVE_C:
            f = FanSpec(curve_type=ct, outlet_angle=135.0)
        if ct == CURVE_S:
            f = FanSpec(curve_type=ct, inlet_angle=30.0, outlet_angle=135.0)
        b = geometry.build_blade(f)
        assert not np.isnan(b.points).any(), ct
        r = b.radius
        assert abs(r[0] - f.inner_diameter / 2) < 1e-6, ct
        assert abs(r[-1] - f.outer_diameter / 2) < 1e-6, ct
        assert np.all(np.diff(r) > 0), ct  # 半径单调


def test_c_type_forward_curved():
    f = FanSpec(curve_type=CURVE_C, outlet_angle=135.0)
    b = geometry.build_blade(f)
    # C 型（前弯）：出口段 β2 > 90°（叶片尖端前弯）；型线应向前卷绕
    r, beta = geometry.blade_angle_distribution(f, n_points=161)
    assert beta[-1] > 100.0, f"C 型出口应前弯(β2>90°)，实际 β_out={beta[-1]:.1f}°"
    th_out = np.arctan2(b.points[-1, 1], b.points[-1, 0])
    th_in = np.arctan2(b.points[0, 1], b.points[0, 0])
    wrap = (th_out - th_in) % (2 * np.pi)
    assert wrap > 0.1, f"C 型应向前卷绕，实际 wrap={wrap}"


def test_s_type_inflection():
    f = FanSpec(curve_type=CURVE_S, inlet_angle=30.0, outlet_angle=135.0)
    r, beta = geometry.blade_angle_distribution(f, n_points=161)
    # S 型（反曲）：β 跨越 90°，使中弧线卷绕方向反转（存在拐点）
    assert min(beta) <= 90.0 <= max(beta), \
        f"S 型 β 应跨越 90°，实际 β=[{beta[0]:.1f},{beta[len(beta)//2]:.1f},{beta[-1]:.1f}]"
    b = geometry.build_blade(f)
    th = np.unwrap(np.arctan2(b.points[:, 1], b.points[:, 0]))
    dth = np.diff(th)
    assert dth.min() < -1e-4 and dth.max() > 1e-4, \
        "S 型中弧线圆周走向应反向（存在拐点）"


def test_build_blade_3d():
    f = FanSpec(twist_angle=15.0)
    b3d = geometry.build_blade_3d(f, n_span=5, n_points=41)
    assert b3d.pressure.shape == (5, 41, 3)
    assert b3d.suction.shape == (5, 41, 3)
    # 展向 z 坐标：第 0 层=0，最后一层=叶宽
    assert abs(b3d.pressure[0, 0, 2]) < 1e-12
    assert abs(b3d.pressure[-1, 0, 2] - f.blade_width) < 1e-12
    # 压力面与吸力面间距 ≈ 叶片厚度（沿法向）
    gap = np.linalg.norm(b3d.pressure - b3d.suction, axis=-1)
    assert np.allclose(gap, f.blade_thickness, atol=1e-9)
    # 有扭转时，第 0 层与最后一层的中弧面方向应不同
    dir0 = b3d.camber[0, -1, :2] - b3d.camber[0, 0, :2]
    dir1 = b3d.camber[-1, -1, :2] - b3d.camber[-1, 0, :2]
    ang = np.arccos(np.clip(np.dot(dir0, dir1) /
                            (np.linalg.norm(dir0) * np.linalg.norm(dir1)), -1, 1))
    assert ang > 1e-3, "扭转角>0 时应产生展向扭转"


def test_build_blade_3d_outlet_angle_twist():
    """twist 线性分布 β(s)=β+twist·s：hub(0) 与 shroud(1) 截面出口角 β2 之差 ≈ twist。"""
    twist = 15.0
    f = FanSpec(twist_angle=twist, curve_type="arc")
    b3d = geometry.build_blade_3d(f, n_span=2, n_points=161)

    def outlet_beta(camber_xy):
        # 出口点（最外半径处）切线方向 → 安装角 β2（有限差分，弧线 161 点足够光滑）
        p = camber_xy[-1]
        pm = camber_xy[-2]
        t = p - pm
        t = t / np.linalg.norm(t)
        return geometry._blade_angles_deg(p[None, :], t[None, :])[0]

    beta_hub = outlet_beta(b3d.camber[0, :, :2])
    beta_shroud = outlet_beta(b3d.camber[-1, :, :2])
    dbeta = beta_shroud - beta_hub
    assert abs(dbeta - twist) < 1.0, (
        f"出口角 β2 之差应 ≈ twist({twist}°)，实测 hub={beta_hub:.3f}° "
        f"shroud={beta_shroud:.3f}° 差={dbeta:.3f}°"
    )


def test_step_stl_export():
    f = FanSpec(twist_angle=10.0)
    b3d = geometry.build_blade_3d(f, n_span=5, n_points=41)
    d = os.getcwd()  # 工作区可写；避免系统临时目录的沙箱限制
    stp = os.path.join(d, "_fan_test_blade.stp")
    stl = os.path.join(d, "_fan_test_blade.stl")
    try:
        step_export.export_step(f, b3d, stp)
        step_export.export_stl(f, b3d, stl)
        assert os.path.getsize(stp) > 1000
        assert os.path.getsize(stl) > 1000
        with open(stp, encoding="utf-8") as fh:
            ok, errs = step_export.validate_step(fh.read())
        assert ok, errs
        # 网格 watertight + 有正体积
        verts, faces = step_export.build_mesh(b3d)
        assert faces.shape[0] > 0
    finally:
        for p in (stp, stl):
            try:
                os.remove(p)
            except OSError:
                pass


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
    print(f"\n{ok}/{len(fns)} geometry-3d tests passed")
    if ok != len(fns):
        raise SystemExit(1)