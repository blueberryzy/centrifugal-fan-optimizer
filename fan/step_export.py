"""STL / CSV 导出：把 3D 叶面网格导出为 CAD 可导入的 .stl 文件与 Excel 友好的 CSV。

纯 numpy + 标准库实现，不依赖任何 CAD 内核（无 OCC/FreeCAD）。

- STL：把叶片 6 组曲面（压力面 / 吸力面 / 轮毂端面 / 前盘端面 / 前缘端面 / 尾缘端面）
  三角化成一个**封闭且法向一致**的三角网格（已验证 watertight）。

单位：内部计算为米，导出 STL 时统一 ×1000 转为**毫米(mm)**（CAD 惯例）。

用法：
    from fan.core import FanSpec
    from fan.geometry import build_blade_3d
    from fan.step_export import export_stl
    b3d = build_blade_3d(FanSpec(), n_span=5, n_points=81)
    export_stl(FanSpec(), b3d, "blade.stl")
"""
from __future__ import annotations

import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from .core import FanSpec, Blade3D

_MM = 1000.0
_TOL_DEC = 6  # 顶点去重时的小数位（毫米）


def _ensure_dir(filename: str) -> None:
    """确保目标文件的父目录存在（不存在则创建）。"""
    d = os.path.dirname(os.path.abspath(filename))
    if d:
        os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------------
# 6 组曲面网格
# ---------------------------------------------------------------------------
def face_grids(blade3d: Blade3D) -> List[Tuple[str, np.ndarray]]:
    """返回叶片的 6 组曲面网格，每组 (V, U, 3)（V=行/展向，U=列/弦向）。"""
    P = np.asarray(blade3d.pressure, dtype=float)
    S = np.asarray(blade3d.suction, dtype=float)
    return [
        ("pressure", P),                                   # (M, N)
        ("suction", S),                                    # (M, N)
        ("hub", np.stack([P[0, :], S[0, :]], 0)),          # (2, N)
        ("shroud", np.stack([P[-1, :], S[-1, :]], 0)),     # (2, N)
        ("leading", np.stack([P[:, 0], S[:, 0]], 0)),      # (2, M)
        ("trailing", np.stack([P[:, -1], S[:, -1]], 0)),   # (2, M)
    ]


def _as_blade_list(blades) -> List[Blade3D]:
    """兼容单叶片或叶片列表。"""
    if isinstance(blades, Blade3D):
        return [blades]
    return list(blades)


def face_grids_multi(blades) -> List[Tuple[str, np.ndarray]]:
    """多叶片（叶轮）的全部 6 组曲面网格（每组名加叶片序号）。"""
    out: List[Tuple[str, np.ndarray]] = []
    for k, b in enumerate(blades):
        for name, g in face_grids(b):
            out.append((f"{name}_{k}", g))
    return out


# ---------------------------------------------------------------------------
# STL
# ---------------------------------------------------------------------------
def _triangulate_grids(grids) -> List[np.ndarray]:
    tris: List[np.ndarray] = []
    for _name, g in grids:
        V, U, _ = g.shape
        for i in range(V - 1):
            for j in range(U - 1):
                a, b = g[i, j], g[i, j + 1]
                c, d = g[i + 1, j + 1], g[i + 1, j]
                tris.append(np.array([a, b, c]))
                tris.append(np.array([a, c, d]))
    return tris


def _dedupe(triangles: List[np.ndarray]):
    vmap: Dict[tuple, int] = {}
    verts: List[np.ndarray] = []
    faces: List[List[int]] = []
    for tri in triangles:
        idxs = []
        for p in tri:
            key = tuple(round(float(v), _TOL_DEC) for v in p)
            if key not in vmap:
                vmap[key] = len(verts)
                verts.append(np.asarray(p, dtype=float))
            idxs.append(vmap[key])
        faces.append(idxs)
    return np.asarray(verts), np.asarray(faces, dtype=int)


def _orient_closed_mesh(verts, faces):
    """把封闭三角网格定向为法向一致（体积>0 表示外法向）。返回 (faces, watertight, connected, volume)。"""
    F = faces.copy()
    nF = F.shape[0]
    edge_faces = defaultdict(list)
    for fi in range(nF):
        a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
        for x, y in [(a, b), (b, c), (c, a)]:
            edge_faces[(min(x, y), max(x, y))].append((fi, x, y))

    watertight = all(len(v) == 2 for v in edge_faces.values())

    def dedges(fi):
        a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
        return [(a, b), (b, c), (c, a)]

    visited = [False] * nF
    for seed in range(nF):
        if visited[seed]:
            continue
        visited[seed] = True
        stack = [seed]
        while stack:
            fi = stack.pop()
            for x, y in dedges(fi):
                key = (min(x, y), max(x, y))
                for fj, fx, fy in edge_faces[key]:
                    if fj == fi or visited[fj]:
                        continue
                    if (fx, fy) == (x, y):          # 同向 -> 翻转邻面
                        F[fj] = F[fj][[0, 2, 1]]
                    visited[fj] = True
                    stack.append(fj)

    connected = bool(np.all(visited))
    v0, v1, v2 = verts[F[:, 0]], verts[F[:, 1]], verts[F[:, 2]]
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if vol < 0:
        F = F[:, [0, 2, 1]]
        vol = -vol
    return F, watertight, connected, vol


def build_mesh(blades) -> Tuple[np.ndarray, np.ndarray]:
    """构建封闭、定向的三角网格（支持单叶片或叶片列表）。返回 (vertices (V,3) 米, faces (F,3))。"""
    lst = _as_blade_list(blades)
    verts, faces = _dedupe(_triangulate_grids(face_grids_multi(lst)))
    faces, watertight, connected, _vol = _orient_closed_mesh(verts, faces)
    if not (watertight and connected):
        raise ValueError(
            f"叶面网格未闭合：watertight={watertight}, connected={connected}；"
            "请检查 build_blade_3d 的截面是否一致。"
        )
    return verts, faces


def export_stl(fan: FanSpec, blades, filename: str,
               binary: bool = False) -> str:
    """导出 STL（单位毫米）。blades 为 Blade3D 或叶片列表（整叶轮）。binary=False 输出 ASCII STL。"""
    _ensure_dir(filename)
    verts, faces = build_mesh(blades)
    verts_mm = verts * _MM

    if binary:
        _write_stl_binary(verts_mm, faces, filename)
    else:
        lines = ["solid fan_blade"]
        for a, b, c in faces:
            p0, p1, p2 = verts_mm[a], verts_mm[b], verts_mm[c]
            n = np.cross(p1 - p0, p2 - p0)
            nn = np.linalg.norm(n)
            n = n / nn if nn > 1e-12 else np.array([0.0, 0.0, 0.0])
            lines.append(f"  facet normal {n[0]:.7g} {n[1]:.7g} {n[2]:.7g}")
            lines.append("    outer loop")
            for p in (p0, p1, p2):
                lines.append(f"      vertex {p[0]:.7g} {p[1]:.7g} {p[2]:.7g}")
            lines.append("    endloop")
            lines.append("  endfacet")
        lines.append("endsolid fan_blade")
        with open(filename, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return filename


def _write_stl_binary(verts_mm, faces, filename):
    header = b"centrifugal fan blade stl" + b"\0" * 80
    n = faces.shape[0]
    import struct
    with open(filename, "wb") as f:
        f.write(header[:80].ljust(80, b"\0"))
        f.write(struct.pack("<I", n))
        for a, b, c in faces:
            p0, p1, p2 = verts_mm[a], verts_mm[b], verts_mm[c]
            n = np.cross(p1 - p0, p2 - p0)
            nn = np.linalg.norm(n)
            n = n / nn if nn > 1e-12 else np.array([0.0, 0.0, 0.0])
            f.write(struct.pack("<3f", *n))
            for p in (p0, p1, p2):
                f.write(struct.pack("<3f", *p))
            f.write(struct.pack("<H", 0))
    return filename


# ---------------------------------------------------------------------------
# 便捷入口
# ---------------------------------------------------------------------------
def export_fan_stl(fan: FanSpec, filename: str, n_span: int = 5,
                   n_points: int = 81, binary: bool = False) -> str:
    from .geometry import build_impeller_3d
    blades = build_impeller_3d(fan, n_span=n_span, n_points=n_points)
    return export_stl(fan, blades, filename, binary=binary)


# ---------------------------------------------------------------------------
# CSV 导出（Excel 友好，utf-8-sig）
# ---------------------------------------------------------------------------
def _fmt_row(vals) -> str:
    """把一行数值串成逗号分隔字符串（.9g 足够精确到纳米级）。"""
    return ",".join(format(float(v), ".9g") for v in vals)


def _csv_param_block(fan: FanSpec) -> str:
    """叶型参数块（长度 m、角度 deg、其它无量纲）。"""
    rows = [
        ("D2", fan.outer_diameter, "m"),
        ("D1", fan.inner_diameter, "m"),
        ("blade_width", fan.blade_width, "m"),
        ("blade_count", fan.blade_count, "-"),
        ("inlet_angle", fan.inlet_angle, "deg"),
        ("outlet_angle", fan.outlet_angle, "deg"),
        ("blade_thickness", fan.blade_thickness, "m"),
        ("curve_type", fan.curve_type, "-"),
        ("twist_angle", fan.twist_angle, "deg"),
    ]
    lines = ["# ===== 叶型参数 (SI) =====", "name,value,unit"]
    for name, val, unit in rows:
        v = val if isinstance(val, str) else format(float(val), ".9g")
        lines.append(f"{name},{v},{unit}")
    return "\n".join(lines)


def _csv_point_cloud_block(blade3d: Blade3D) -> str:
    """三块点云：中弧面 / 压力面 / 吸力面，每块带 x,y,z 表头（单位 m）。"""

    def block(title: str, arr: np.ndarray) -> str:
        lines = [f"# {title} (x,y,z 单位 m)", "x,y,z"]
        lines += [_fmt_row(p) for p in np.asarray(arr, dtype=float).reshape(-1, 3)]
        return "\n".join(lines)

    return "\n\n".join([
        block("===== 中弧面 camber point cloud =====", blade3d.camber),
        block("===== 压力面 pressure point cloud =====", blade3d.pressure),
        block("===== 吸力面 suction point cloud =====", blade3d.suction),
    ])


def export_blade3d_csv(blade3d: Blade3D, filename: str) -> str:
    """由 Blade3D 直接写出 3D 点云 CSV（中弧面 + 压力面 + 吸力面，单位 m）。"""
    _ensure_dir(filename)
    text = ("# centrifugal fan blade 3D point clouds (units: m)\n"
            + _csv_point_cloud_block(blade3d) + "\n")
    with open(filename, "w", encoding="utf-8-sig", newline="") as f:
        f.write(text)
    return filename


def export_csv(fan: FanSpec, filename: str, n_span: int = 5,
               n_points: int = 81) -> str:
    """导出叶片参数 + 3D 点云 CSV（表头 + 三块数据，逗号分隔，utf-8-sig）。

    ①叶型参数（D2/D1/叶宽/Z/β1/β2/厚度/型线/扭转角）；
    ②中弧面 3D 点云（x,y,z 单位 m）；
    ③压力面 / 吸力面点云（各带列 x,y,z 单位 m）。
    """
    _ensure_dir(filename)
    from .geometry import build_blade_3d
    b3d = build_blade_3d(fan, n_span=n_span, n_points=n_points)
    text = _csv_param_block(fan) + "\n\n" + _csv_point_cloud_block(b3d) + "\n"
    with open(filename, "w", encoding="utf-8-sig", newline="") as f:
        f.write(text)
    return filename


__all__ = [
    "face_grids", "build_mesh", "export_stl",
    "export_fan_stl",
    "export_csv", "export_blade3d_csv",
]


if __name__ == "__main__":
    import sys
    from .core import FanSpec
    try:
        from .geometry import build_blade_3d
        b3d = build_blade_3d(FanSpec(twist_angle=12.0), n_span=5, n_points=61)
    except Exception as e:
        print("geometry.build_blade_3d 不可用，使用内联网格：", e)
        sys.exit(2)

    fan = FanSpec(twist_angle=12.0)
    export_stl(fan, b3d, "_blade_test.stl")

    verts, faces = build_mesh(b3d)
    print(f"mesh: {verts.shape[0]} verts, {faces.shape[0]} faces (watertight+oriented OK)")
