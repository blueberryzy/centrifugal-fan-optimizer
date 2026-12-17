"""STEP / STL 导出：把 3D 叶面网格导出为 CAD 可导入的 .stp 与 .stl 文件。

纯 numpy + 标准库实现，不依赖任何 CAD 内核（无 OCC/FreeCAD）。

- STL：把叶片 6 组曲面（压力面 / 吸力面 / 轮毂端面 / 前盘端面 / 前缘端面 / 尾缘端面）
  三角化成一个**封闭且法向一致**的三角网格（已验证 watertight）。
- STEP：AP214 (AUTOMOTIVE_DESIGN) 文本。把 6 组曲面输出为 **1 次 B 样条曲面**
  (B_SPLINE_SURFACE_WITH_KNOTS, degree 1 = 精确的分片双线性 loft)，并用
  ADVANCED_FACE / EDGE_LOOP / EDGE_CURVE / VERTEX_POINT 组织成 OPEN_SHELL 曲面壳
  （相邻面共享边，拓扑闭合）。

单位：内部计算为米，导出时统一 ×1000 转为**毫米(mm)**（CAD 惯例）；
STEP 以 SI_UNIT(.MILLI.,.METRE.) 声明毫米。

用法：
    from fan.core import FanSpec
    from fan.geometry import build_blade_3d
    from fan.step_export import export_step, export_stl, validate_step
    b3d = build_blade_3d(FanSpec(), n_span=5, n_points=81)
    export_stl(FanSpec(), b3d, "blade.stl")
    export_step(FanSpec(), b3d, "blade.stp")
"""
from __future__ import annotations

import math
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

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
# STEP (AP214, OPEN_SHELL of 6 degree-1 B-spline faces)
# ---------------------------------------------------------------------------
def _knots1(k: int) -> Tuple[List[int], List[int]]:
    """1 次 B 样条的钳制节点向量与重复度（k 个控制点）。"""
    return list(range(k)), [2] + [1] * (k - 2) + [2]


def _f(x: float) -> str:
    return format(float(x), ".9g")


def _face_sense(g: np.ndarray, center: np.ndarray) -> str:
    """判断曲面在 ADVANCED_FACE 中的同向标志：使面法向指向实体外侧。

    g: (V,U,3) 曲面控制网格；center: 实体重心 (3,)。
    返回 ".T." 或 ".F."。
    """
    V, U, _ = g.shape
    su = g[0, min(1, U - 1)] - g[0, 0]
    sv = g[min(1, V - 1), 0] - g[0, 0]
    n = np.cross(su, sv)
    nn = float(np.linalg.norm(n))
    if nn < 1e-12:
        return ".T."
    n = n / nn
    fc = g.reshape(-1, 3).mean(axis=0)
    outward = fc - center
    return ".T." if float(np.dot(n, outward)) > 0.0 else ".F."


class _StepWriter:
    def __init__(self):
        self.lines: List[str] = []
        self._n = 0

    def nxt(self) -> int:
        self._n += 1
        return self._n

    def emit(self, s: str) -> int:
        eid = self.nxt()
        self.lines.append(f"#{eid} = {s}")
        return eid

    def point(self, x, y, z) -> int:
        return self.emit(f"CARTESIAN_POINT('',({_f(x)},{_f(y)},{_f(z)}))")

    def bspline_curve_deg1(self, pts: List[int]) -> int:
        k = len(pts)
        mults, knots = _knots1(k)
        refs = ",".join(f"#{p}" for p in pts)
        m = ",".join(map(str, mults))
        kk = ",".join(map(str, knots))
        return self.emit(
            f"B_SPLINE_CURVE_WITH_KNOTS('',1,({refs}),.UNSPECIFIED.,.F.,.F.,"
            f"({m}),({kk}),.UNSPECIFIED.)"
        )

    def bspline_surface_deg1(self, idgrid) -> int:
        """idgrid: (V,U) 的对象数组（元素为 CARTESIAN_POINT 的实体 id）。"""
        V, U = idgrid.shape
        rows = []
        for i in range(V):
            rows.append("(" + ",".join(f"#{idgrid[i, j]}" for j in range(U)) + ")")
        ctrl = "(" + ",".join(rows) + ")"
        um, uk = _knots1(U)
        vm, vk = _knots1(V)
        ums = ",".join(map(str, um))
        uks = ",".join(map(str, uk))
        vms = ",".join(map(str, vm))
        vks = ",".join(map(str, vk))
        return self.emit(
            f"B_SPLINE_SURFACE_WITH_KNOTS('',1,1,{ctrl},.UNSPECIFIED.,.F.,.F.,.F.,"
            f"({ums}),({vms}),({uks}),({vks}),.UNSPECIFIED.)"
        )

    def vertex_point(self, pt_id: int) -> int:
        return self.emit(f"VERTEX_POINT('',#{pt_id})")

    def edge_curve(self, v0, v1, curve_id) -> int:
        return self.emit(f"EDGE_CURVE('',#{v0},#{v1},#{curve_id},.T.)")

    def oriented_edge(self, edge_id, v_start, v_end, orient: str) -> int:
        return self.emit(f"ORIENTED_EDGE('',#{v_start},#{v_end},#{edge_id},{orient})")

    def edge_loop(self, oe_ids: List[int]) -> int:
        return self.emit("EDGE_LOOP('',(" + ",".join(f"#{i}" for i in oe_ids) + "))")

    def face_outer_bound(self, loop_id) -> int:
        return self.emit(f"FACE_OUTER_BOUND('',#{loop_id},.T.)")

    def advanced_face(self, surf_id, bound_id, sense=".T.") -> int:
        return self.emit(f"ADVANCED_FACE('',(#{bound_id}),#{surf_id},{sense})")

    def closed_shell(self, face_ids: List[int]) -> int:
        return self.emit("CLOSED_SHELL('',(" + ",".join(f"#{i}" for i in face_ids) + "))")

    def manifold_solid(self, shell_id) -> int:
        return self.emit(f"MANIFOLD_SOLID_BREP('',#{shell_id})")

    def direction(self, vec) -> int:
        v = np.asarray(vec, dtype=float)
        n = float(np.linalg.norm(v))
        v = v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])
        return self.emit(f"DIRECTION('',({_f(v[0])},{_f(v[1])},{_f(v[2])}))")

    def vector(self, dir_id, length) -> int:
        return self.emit(f"VECTOR('',#{dir_id},{_f(length)})")

    def line(self, pt_id, p1, p2) -> int:
        d = np.asarray(p2, dtype=float) - np.asarray(p1, dtype=float)
        length = float(np.linalg.norm(d))
        dir_id = self.direction(d)
        vec_id = self.vector(dir_id, length)
        return self.emit(f"LINE('',#{pt_id},#{vec_id})")

    def plane(self, loc_pt_id, normal, ref) -> int:
        axis_id = self.direction(normal)
        ref_id = self.direction(ref)
        ap = self.emit(f"AXIS2_PLACEMENT_3D('',#{loc_pt_id},#{axis_id},#{ref_id})")
        return self.emit(f"PLANE('',#{ap})")

    def faceted_brep(self, shell_id) -> int:
        return self.emit(f"FACETED_BREP('',#{shell_id})")

    def brep_shape(self, item_id, ctx_id) -> int:
        return self.emit(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',(#{item_id}),#{ctx_id})")

    def brep_shape_items(self, item_ids, ctx_id) -> int:
        refs = ",".join(f"#{i}" for i in item_ids)
        return self.emit(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',({refs}),#{ctx_id})")


def _step_context(w: _StepWriter) -> int:
    u = w.emit("(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))")
    a = w.emit("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
    s = w.emit("(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT())")
    gunc = w.emit(
        f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.0e-06),#{u},"
        "'distance_accuracy_value','confusion accuracy')"
    )
    ctx = w.emit(
        f"(GEOMETRIC_REPRESENTATION_CONTEXT(3) "
        f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{gunc})) "
        f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{u},#{a},#{s})) "
        "REPRESENTATION_CONTEXT('Context 1','3D'))"
    )
    return ctx


def _emit_faceted_solid(w: "_StepWriter", verts: np.ndarray, faces: np.ndarray) -> int:
    """把一个封闭、外法向定向的三角网格写成一个 FACETED_BREP 实体，返回实体 id。"""
    verts_mm = verts * _MM

    # 1) 顶点 -> CARTESIAN_POINT（去重）
    pt_map: Dict[tuple, int] = {}
    for p in verts_mm:
        key = tuple(round(float(v), _TOL_DEC) for v in p)
        if key not in pt_map:
            pt_map[key] = w.point(p[0], p[1], p[2])
    v_pid = [pt_map[tuple(round(float(v), _TOL_DEC) for v in p)] for p in verts_mm]

    # 2) VERTEX_POINT
    vertex_registry: Dict[int, int] = {}

    def vertex_for(pid: int) -> int:
        if pid not in vertex_registry:
            vertex_registry[pid] = w.vertex_point(pid)
        return vertex_registry[pid]

    # 3) 共享边注册（LINE 边）
    edge_registry: Dict[tuple, dict] = {}

    def edge_for(i1: int, i2: int) -> tuple:
        v1 = vertex_for(v_pid[i1])
        v2 = vertex_for(v_pid[i2])
        key = (min(v1, v2), max(v1, v2))
        if key not in edge_registry:
            line_id = w.line(v_pid[i1], verts_mm[i1], verts_mm[i2])
            edge_id = w.edge_curve(v1, v2, line_id)
            edge_registry[key] = dict(canon=(v1, v2), edge=edge_id)
        rec = edge_registry[key]
        cv1, cv2 = rec["canon"]
        orient = ".T." if (v1, v2) == (cv1, cv2) else ".F."
        return rec["edge"], cv1, cv2, orient

    # 4) 逐三角形生成 FACETED_BREP 的 ADVANCED_FACE
    face_ids: List[int] = []
    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        pa, pb, pc = verts_mm[a], verts_mm[b], verts_mm[c]
        normal = np.cross(pb - pa, pc - pa)          # 已朝外
        plane_id = w.plane(v_pid[a], normal, pb - pa)
        oe_ids = []
        for i1, i2 in ((a, b), (b, c), (c, a)):
            eid, cv1, cv2, orient = edge_for(i1, i2)
            oe_ids.append(w.oriented_edge(eid, cv1, cv2, orient))
        loop_id = w.edge_loop(oe_ids)
        bound_id = w.face_outer_bound(loop_id)
        face_ids.append(w.advanced_face(plane_id, bound_id, ".T."))

    # 5) 单个叶片的封闭实体（每片叶片独立成体，避免"多个不相连闭壳拼成一个实体"导致非法拓扑）
    shell_id = w.closed_shell(face_ids)
    return w.faceted_brep(shell_id)


def export_step(fan: FanSpec, blades, filename: str) -> str:
    """导出 STEP（AP214 FACETED_BREP 三角面片实体，单位毫米）。

    每片叶片为独立的封闭实体（FACETED_BREP），所有实体放入同一个表示；
    这样才是拓扑合法的 manifold 实体（避免把多个不相连的闭壳拼成一个实体导致导入器卡死）。
    blades 为 Blade3D 或叶片列表（整叶轮）。
    """
    _ensure_dir(filename)
    blades = _as_blade_list(blades)

    w = _StepWriter()
    ctx_id = _step_context(w)

    solid_ids: List[int] = []
    for blade in blades:
        verts, faces = build_mesh([blade])          # 单叶片封闭、定向网格
        solid_ids.append(_emit_faceted_solid(w, verts, faces))

    w.brep_shape_items(solid_ids, ctx_id)

    body = "\n".join(w.lines)
    text = (
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('centrifugal fan impeller (N blades, faceted solids)'),'2;1');\n"
        "FILE_NAME('fan_impeller.stp','2026-12-17T00:00:00',"
        "('centrifugal-fan-optimizer'),(''),'','','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        f"{body}\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    )
    with open(filename, "w", encoding="utf-8") as f:
        f.write(text)
    return filename


# ---------------------------------------------------------------------------
# 便捷入口 + 校验
# ---------------------------------------------------------------------------
def export_fan_step(fan: FanSpec, filename: str, n_span: int = 3,
                    n_points: int = 13) -> str:
    from .geometry import build_impeller_3d
    blades = build_impeller_3d(fan, n_span=n_span, n_points=n_points)
    return export_step(fan, blades, filename)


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


def validate_step(text: str) -> Tuple[bool, List[str]]:
    """STEP 结构校验：头尾、实体定义、引用解析、括号平衡。"""
    import re
    errors: List[str] = []
    if not text.lstrip().startswith("ISO-10303-21;"):
        errors.append("缺少 ISO-10303-21; 头")
    if not text.rstrip().endswith("END-ISO-10303-21;"):
        errors.append("缺少 END-ISO-10303-21; 尾")
    if "HEADER;" not in text or "DATA;" not in text:
        errors.append("缺少 HEADER;/DATA; 段")
    if text.count("(") != text.count(")"):
        errors.append("括号不平衡")
    defined = set(int(m.group(1)) for m in re.finditer(r"^#(\d+)\s*=", text, re.M))
    refs = set(int(m.group(1)) for m in re.finditer(r"#(\d+)", text))
    missing = sorted(refs - defined)
    if missing:
        errors.append(f"引用了未定义实体：{missing[:12]}{'...' if len(missing) > 12 else ''}")
    for need in ("PLANE", "LINE", "ADVANCED_FACE", "CLOSED_SHELL",
                 "FACETED_BREP", "ADVANCED_BREP_SHAPE_REPRESENTATION"):
        if need not in text:
            errors.append(f"缺少实体 {need}")
    return (len(errors) == 0), errors


__all__ = [
    "face_grids", "build_mesh", "export_stl", "export_step",
    "export_fan_step", "export_fan_stl",
    "export_csv", "export_blade3d_csv",
    "validate_step",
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
    export_step(fan, b3d, "_blade_test.stp")

    verts, faces = build_mesh(b3d)
    print(f"mesh: {verts.shape[0]} verts, {faces.shape[0]} faces (watertight+oriented OK)")

    with open("_blade_test.stp", encoding="utf-8") as f:
        ok, errs = validate_step(f.read())
    print("validate_step:", "OK" if ok else "FAIL", errs)
    if not ok:
        sys.exit(1)
