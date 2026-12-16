"""CSV / OpenFOAM / CFX 导出接口的自测（内置 Python，无 pytest 依赖）。"""
import os
import shutil

from fan.core import FanSpec
from fan import geometry
from fan import step_export
from fan import cfd_export

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TMP = os.path.join(_PROJECT_DIR, "_exports_test_tmp")


def _make_fan():
    return FanSpec(twist_angle=12.0)


def test_export_csv():
    os.makedirs(_TMP, exist_ok=True)
    p = os.path.join(_TMP, "fan.csv")
    step_export.export_csv(_make_fan(), p, n_span=5, n_points=41)
    assert os.path.isfile(p) and os.path.getsize(p) > 0
    with open(p, "rb") as fh:
        raw = fh.read()
    # utf-8-sig BOM（Excel 友好）
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert len(lines) > 0
    assert "x,y,z" in text
    # 叶型参数块应包含关键字段
    for token in ("D2", "D1", "blade_width", "inlet_angle",
                  "outlet_angle", "curve_type", "twist_angle"):
        assert token in text, token
    assert "叶型参数" in text


def test_export_blade3d_csv():
    os.makedirs(_TMP, exist_ok=True)
    b3d = geometry.build_blade_3d(_make_fan(), n_span=5, n_points=41)
    p = os.path.join(_TMP, "blade3d.csv")
    step_export.export_blade3d_csv(b3d, p)
    with open(p, encoding="utf-8-sig") as fh:
        text = fh.read()
    assert "x,y,z" in text
    assert "pressure" in text and "suction" in text and "camber" in text


def test_export_openfoam_case():
    case = os.path.join(_TMP, "case")
    cfd_export.export_openfoam_case(_make_fan(), case, n_span=5, n_points=41)
    assert os.path.isdir(case)
    for rel in ("system/controlDict", "system/blockMeshDict",
                "system/snappyHexMeshDict", "system/decomposeParDict",
                "Allrun", "README.md",
                "constant/transportProperties",
                "constant/turbulenceProperties",
                "constant/triSurface/fan_blade.stl"):
        assert os.path.isfile(os.path.join(case, rel)), rel
    with open(os.path.join(case, "constant", "triSurface", "fan_blade.stl"),
              encoding="utf-8") as fh:
        stl = fh.read()
    assert stl.startswith("solid fan_blade") and "facet normal" in stl
    with open(os.path.join(case, "system", "snappyHexMeshDict"),
              encoding="utf-8") as fh:
        snappy = fh.read()
    assert "snappyHexMeshDict" in snappy and "fan_blade.stl" in snappy
    with open(os.path.join(case, "Allrun"), encoding="utf-8") as fh:
        allrun = fh.read()
    assert "blockMesh" in allrun and "snappyHexMesh" in allrun


def test_export_cfx_guide():
    os.makedirs(_TMP, exist_ok=True)
    p = os.path.join(_TMP, "cfx_guide.md")
    cfd_export.export_cfx_guide(_make_fan(), p)
    assert os.path.isfile(p) and os.path.getsize(p) > 0
    with open(p, encoding="utf-8") as fh:
        text = fh.read()
    assert "ANSYS CFX" in text or "CFX" in text
    assert "Rotating" in text


def teardown_tmp():
    shutil.rmtree(_TMP, ignore_errors=True)


if __name__ == "__main__":
    import traceback
    teardown_tmp()
    os.makedirs(_TMP, exist_ok=True)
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
    teardown_tmp()
    print(f"\n{ok}/{len(fns)} export tests passed")
    if ok != len(fns):
        raise SystemExit(1)