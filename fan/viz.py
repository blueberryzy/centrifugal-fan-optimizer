"""纯 SVG 可视化（仅依赖 numpy 与标准库，不引入任何第三方绘图包）。

所有函数返回可直接嵌入 HTML 的 SVG 字符串；统一深色背景 + 浅色线条配色。
坐标系约定与原项目一致：叶轮几何原点在叶轮中心，单位 m。
"""
from __future__ import annotations

import html
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .core import BladeCurve, FanSpec, impeller_sketch

# ---------------------------------------------------------------------------
# 统一配色（深色背景 / 浅色线）
# ---------------------------------------------------------------------------
_BG = "#0f172a"       # 图形背景
_PANEL = "#111827"    # 卡片/面板背景
_GRID = "#334155"     # 网格线
_AXIS = "#475569"     # 坐标轴边框
_TEXT = "#e2e8f0"     # 主文字
_MUTED = "#94a3b8"    # 次级文字/刻度
_CYAN = "#22d3ee"     # 叶片中弧线 / 主曲线
_BLUE = "#60a5fa"     # 吸力面
_INDIGO = "#a5b4fc"   # 压力面
_PINK = "#f472b6"     # Pareto 前沿
_GREEN = "#4ade80"
_AMBER = "#fbbf24"
_RED = "#f87171"
_VIOLET = "#c084fc"
_STEEL = "#64748b"    # 内圆
_SILVER = "#cbd5e1"   # 外圆

_CURVE_COLORS = [_CYAN, _PINK, _GREEN, _AMBER, _RED, _VIOLET, _BLUE, _INDIGO]

_clip_counter = 0


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _esc(s: str) -> str:
    """HTML 转义，用于文本节点。"""
    return html.escape(str(s), quote=True)


def _fmt_num(v: float) -> str:
    """刻度/坐标数字的紧凑格式化。"""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(v):
        return str(v)
    return f"{v:.6g}"


def _new_clip_id() -> str:
    global _clip_counter
    _clip_counter += 1
    return f"clip{_clip_counter}"


def _nice_ticks(lo: float, hi: float, n: int = 6) -> List[float]:
    """在 [lo, hi] 内生成"美观"的刻度值。"""
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
        return []
    if hi == lo:
        return [lo]
    span = hi - lo
    step0 = span / max(n, 1)
    mag = 10.0 ** math.floor(math.log10(step0))
    step = mag
    for m in (1.0, 2.0, 5.0, 10.0):
        if step0 <= m * mag:
            step = m * mag
            break
    start = math.ceil(lo / step) * step
    ticks: List[float] = []
    v = start
    while v <= hi + step * 1e-9:
        ticks.append(v)
        v += step
    return ticks


def _pad_range(lo: float, hi: float, frac: float = 0.08) -> Tuple[float, float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return lo, hi
    if hi == lo:
        d = abs(hi) * 0.1 or 1.0
        return lo - d, hi + d
    d = (hi - lo) * frac
    if d == 0:
        d = abs(hi) * 0.1 or 1.0
    return lo - d, hi + d


def _as_xy(arr) -> Optional[np.ndarray]:
    """把任意输入规整为 (N, 2) 浮点数组（取前两列）；失败返回 None。"""
    if arr is None:
        return None
    try:
        a = np.asarray(arr, dtype=float)
    except Exception:
        return None
    if a.ndim != 2 or a.shape[1] < 2 or a.shape[0] == 0:
        return None
    return a[:, :2]


def _svg_polyline(pts: np.ndarray, X, Y, color: str, width: float = 2.0,
                  dash: Optional[str] = None, opacity: float = 1.0) -> str:
    if pts is None or len(pts) < 2:
        return ""
    coords = " ".join(f"{X(x):.2f},{Y(y):.2f}" for x, y in pts)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' stroke-opacity="{opacity}"' if opacity != 1.0 else ""
    return (f'<polyline points="{coords}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{d}{o}/>')


def _svg_polygon(pts: np.ndarray, X, Y, fill: str, fill_opacity: float = 0.35,
                 stroke: Optional[str] = None, stroke_width: float = 1.0) -> str:
    if pts is None or len(pts) < 3:
        return ""
    coords = " ".join(f"{X(x):.2f},{Y(y):.2f}" for x, y in pts)
    s = f' stroke="{stroke}" stroke-width="{stroke_width}"' if stroke else ""
    return (f'<polygon points="{coords}" fill="{fill}" fill-opacity="{fill_opacity}"{s}/>')


def _legend_item(x: float, y: float, color: str, label: str, shape: str = "line") -> str:
    """返回一个图例条目（色块/线 + 文字）。"""
    if shape == "line":
        sw = (f'<line x1="{x}" y1="{y - 4}" x2="{x + 18}" y2="{y - 4}" '
              f'stroke="{color}" stroke-width="3"/>')
    elif shape == "dash":
        sw = (f'<line x1="{x}" y1="{y - 4}" x2="{x + 18}" y2="{y - 4}" '
              f'stroke="{color}" stroke-width="2" stroke-dasharray="5,4"/>')
    else:  # fill
        sw = (f'<rect x="{x}" y="{y - 8}" width="18" height="10" fill="{color}" '
              f'fill-opacity="0.5" stroke="{color}" stroke-width="1"/>')
    return (sw
            + f'<text x="{x + 26}" y="{y}" fill="{_MUTED}" font-size="12">{_esc(label)}</text>')


def _legend_block(items, start_x=34.0, start_y=560.0, col_step=106.0, row_step=22.0):
    """底部横排图例：按 x 阈值自动换行，避免与叶轮/蜗壳图重叠。

    items: [(color, label, shape), ...]
    """
    parts: List[str] = []
    x, y = start_x, start_y
    for color, label, shape in items:
        parts.append(_legend_item(x, y, color, label, shape))
        x += col_step
        if x > 470.0:
            x = start_x
            y += row_step
    return parts


# ---------------------------------------------------------------------------
# 叶片数据获取（优先 fan.geometry.build_impeller，缺失时本地兜底）
# ---------------------------------------------------------------------------
def _fallback_blades(fan: FanSpec) -> List[dict]:
    """本地单圆弧叶型兜底：按 core 里"单圆弧（经典做法）"生成 Z 片中弧线+吸/压面。

    仅在 fan.geometry 尚未就绪时使用，产出结构与其契约一致：
        [{'mid': (N,2), 'suction': (N,2), 'pressure': (N,2)}, ...]
    """
    r1 = float(fan.inner_diameter) / 2.0
    r2 = float(fan.outer_diameter) / 2.0
    b1 = math.radians(fan.inlet_angle)
    b2 = math.radians(fan.outlet_angle)
    t = max(float(fan.blade_thickness), 1e-6)
    z = max(int(fan.blade_count), 1)

    denom = r2 * math.cos(b2) - r1 * math.cos(b1)
    n = 80
    if abs(denom) < 1e-12:
        # 近似纯径向叶片 → 直线
        rr = np.linspace(r1, r2, n)
        mid = np.c_[rr, np.zeros_like(rr)]
        normal = np.zeros((n, 2))
        normal[:, 1] = 1.0
    else:
        rho = (r2 * r2 - r1 * r1) / (2.0 * denom)
        cx = r1 + rho * math.cos(b1)
        cy = -rho * math.sin(b1)
        theta1 = math.atan2(-cy, r1 - cx)          # = pi - beta1
        # 沿顺时针（theta 减小）扫描，找到半径首次达到 r2 处
        theta_scan = theta1 - np.linspace(0.0, 2.0 * math.pi, 4000)
        rr_scan = np.hypot(cx + rho * np.cos(theta_scan), cy + rho * np.sin(theta_scan))
        cross = np.where(rr_scan >= r2)[0]
        theta2 = theta_scan[cross[0]] if cross.size else theta1 - np.pi
        th = np.linspace(theta1, theta2, n)
        px = cx + rho * np.cos(th)
        py = cy + rho * np.sin(th)
        mid = np.c_[px, py]
        # 曲线法向（远离圆心 C 的方向）
        normal = np.c_[px - cx, py - cy]
        nrm = np.linalg.norm(normal, axis=1, keepdims=True)
        nrm[nrm == 0] = 1.0
        normal = normal / nrm

    suction = mid + (t / 2.0) * normal
    pressure = mid - (t / 2.0) * normal

    blades: List[dict] = []
    for i in range(z):
        ang = i * 2.0 * math.pi / z
        c, s = math.cos(ang), math.sin(ang)

        def rot(pts):
            return np.c_[pts[:, 0] * c - pts[:, 1] * s,
                         pts[:, 0] * s + pts[:, 1] * c]

        blades.append({"mid": rot(mid), "suction": rot(suction), "pressure": rot(pressure)})
    return blades


def _from_stacked(mid, suction=None, pressure=None) -> List[dict]:
    mid = np.asarray(mid, dtype=float) if mid is not None else None
    suction = np.asarray(suction, dtype=float) if suction is not None else None
    pressure = np.asarray(pressure, dtype=float) if pressure is not None else None
    if mid is not None and mid.ndim == 3:
        nb = mid.shape[0]
    elif suction is not None and suction.ndim == 3:
        nb = suction.shape[0]
    elif pressure is not None and pressure.ndim == 3:
        nb = pressure.shape[0]
    else:
        return [{"mid": _as_xy(mid), "suction": _as_xy(suction), "pressure": _as_xy(pressure)}]
    out = []
    for i in range(nb):
        m = mid[i] if mid is not None and mid.ndim == 3 else mid
        s = suction[i] if suction is not None and suction.ndim == 3 else suction
        p = pressure[i] if pressure is not None and pressure.ndim == 3 else pressure
        out.append({"mid": _as_xy(m), "suction": _as_xy(s), "pressure": _as_xy(p)})
    return out


def _normalize_blades(out) -> List[dict]:
    """把 build_impeller 的多种可能返回形态统一为 list[dict]。"""
    if out is None:
        return []

    # 单个 BladeCurve
    if hasattr(out, "points"):
        return [{"mid": _as_xy(getattr(out, "points", None)),
                 "suction": _as_xy(getattr(out, "suction", None)),
                 "pressure": _as_xy(getattr(out, "pressure", None))}]

    # dict
    if isinstance(out, dict):
        if "blades" in out:
            return _normalize_blades(out["blades"])
        mid = out.get("points") or out.get("mid") or out.get("midline")
        return _from_stacked(mid, out.get("suction"), out.get("pressure"))

    # list / tuple
    if isinstance(out, (list, tuple)):
        if len(out) == 3:
            try:
                first = np.asarray(out[0]) if out[0] is not None else None
                if first is not None and first.ndim == 3 and first.shape[0] > 1:
                    return _from_stacked(out[0], out[1], out[2])
            except Exception:
                pass
        res: List[dict] = []
        for item in out:
            if item is None:
                continue
            if hasattr(item, "points"):
                res.append({"mid": _as_xy(item.points),
                            "suction": _as_xy(item.suction),
                            "pressure": _as_xy(item.pressure)})
            else:
                arr = np.asarray(item, dtype=float)
                if arr.ndim == 3:
                    res.extend(_from_stacked(arr))
                else:
                    res.append({"mid": _as_xy(arr), "suction": None, "pressure": None})
        return res

    # ndarray
    arr = np.asarray(out, dtype=float)
    if arr.ndim == 3:
        return _from_stacked(arr)
    return [{"mid": _as_xy(arr), "suction": None, "pressure": None}]


def get_blades(fan: FanSpec, blade: Optional[BladeCurve] = None) -> List[dict]:
    """返回全部叶片数据（list[dict]），fan.geometry 就绪时优先用之，否则本地兜底。"""
    try:
        from .geometry import build_impeller  # type: ignore
        try:
            res = _normalize_blades(build_impeller(fan))
            if res:
                return res
        except Exception:
            pass
    except Exception:
        pass
    return _fallback_blades(fan)


# ---------------------------------------------------------------------------
# 1. 叶轮与叶片型线
# ---------------------------------------------------------------------------
def blade_svg(fan: FanSpec, blade: Optional[BladeCurve] = None,
              title: str = "叶轮与叶片型线") -> str:
    """绘制叶轮内圆、外圆、蜗壳外沿、全部叶片（中弧线亮色、吸/压面浅色闭合多边形）。

    参数
    ----
    fan   : FanSpec 叶轮几何
    blade : BladeCurve | None  可选，单独以橙色高亮的一条叶片（叠加绘制）
    title : 图表标题

    返回：可直接嵌入 HTML 的 SVG 字符串（viewBox 0 0 560 620）。
    """
    inner, outer, volute = impeller_sketch(fan)
    r_inner = float(fan.inner_diameter) / 2.0
    r_outer = float(fan.outer_diameter) / 2.0
    r_volute = float(fan.outer_diameter) / 2.0 + float(fan.cut_off_gap)

    limit = r_volute * 1.18 if r_volute > 0 else r_outer * 1.2
    cx = 280.0
    cy = 326.0
    scale = 252.0 / limit

    def X(x):
        return cx + float(x) * scale

    def Y(y):
        return cy - float(y) * scale

    parts: List[str] = []
    parts.append(f'<rect x="0" y="0" width="560" height="620" fill="{_BG}"/>')
    parts.append(f'<text x="280" y="30" fill="{_TEXT}" font-size="18" font-weight="600" '
                 f'text-anchor="middle">{_esc(title)}</text>')

    blades = get_blades(fan, blade)

    # 蜗壳外沿（虚线）、外圆、内圆
    parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r_volute * scale:.2f}" '
                 f'fill="none" stroke="{_AMBER}" stroke-width="1.5" '
                 f'stroke-dasharray="6,4" stroke-opacity="0.85"/>')

    # 叶片吸/压面（浅色闭合多边形）+ 中弧线（亮色）
    for b in blades:
        mid = b.get("mid")
        suction = b.get("suction")
        pressure = b.get("pressure")
        if suction is not None and pressure is not None:
            poly = np.vstack([suction, pressure[::-1], suction[:1]])
            parts.append(_svg_polygon(poly, X, Y, _BLUE, 0.28, stroke=_BLUE, stroke_width=0.7))
        if mid is not None:
            parts.append(_svg_polyline(mid, X, Y, _CYAN, width=2.0, opacity=0.95))

    # 外圆、内圆叠在上层，保证轮廓清晰
    parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r_outer * scale:.2f}" '
                 f'fill="none" stroke="{_SILVER}" stroke-width="2"/>')
    parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r_inner * scale:.2f}" '
                 f'fill="none" stroke="{_STEEL}" stroke-width="1.5"/>')

    # 单独高亮一条叶片（若传入）
    if blade is not None:
        bm = _as_xy(getattr(blade, "points", None))
        bs = _as_xy(getattr(blade, "suction", None))
        bp = _as_xy(getattr(blade, "pressure", None))
        if bs is not None and bp is not None:
            poly = np.vstack([bs, bp[::-1], bs[:1]])
            parts.append(_svg_polygon(poly, X, Y, _AMBER, 0.25, stroke=_AMBER, stroke_width=1.0))
        if bm is not None:
            parts.append(_svg_polyline(bm, X, Y, _AMBER, width=2.5))

    # 图例（底部横排，避免与叶轮重叠）
    parts.extend(_legend_block([
        (_CYAN, "叶片中弧线", "line"),
        (_BLUE, "吸力/压力面", "fill"),
        (_SILVER, "外圆", "line"),
        (_STEEL, "内圆", "line"),
        (_AMBER, "蜗壳外沿", "dash"),
    ], start_y=565.0))

    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 620" '
            'role="img" aria-label="' + _esc(title) + '">' + "".join(parts) + "</svg>")


# ---------------------------------------------------------------------------
# 2. 蜗壳与叶轮
# ---------------------------------------------------------------------------
def volute_svg(fan: FanSpec, impeller_blades: bool = True,
               title: str = "蜗壳与叶轮") -> str:
    """绘制内圆、外圆、全部叶片、蜗壳对数螺旋外壁、舌部点与进风口（钟形口）外圆。

    等比例坐标映射，深色背景 + 浅色线条，与 blade_svg 风格一致。
    返回：可直接嵌入 HTML 的 SVG 字符串（viewBox 0 0 560 620）。

    参数
    ----
    fan             : FanSpec 叶轮几何
    impeller_blades : 是否叠加绘制全部叶片
    title           : 图表标题
    """
    r_inner = float(fan.inner_diameter) / 2.0
    r_outer = float(fan.outer_diameter) / 2.0

    volute = None
    inlet = None
    try:
        from .geometry import build_volute, build_inlet  # type: ignore
        volute = build_volute(fan)
        inlet = build_inlet(fan)
    except Exception:
        volute = None
        inlet = None

    if volute is not None:
        spiral = _as_xy(volute.get("points"))
        r_end = float(volute.get("r_end") or (r_outer + float(fan.cut_off_gap)))
        carr = np.asarray(volute.get("cutoff"), dtype=float).reshape(-1, 2) \
            if volute.get("cutoff") is not None else None
        cutoff = carr
    else:
        gap = float(fan.cut_off_gap)
        rr = r_outer + gap
        th = np.linspace(0.0, 2.0 * math.pi, 240)
        spiral = np.column_stack([rr * np.cos(th), rr * np.sin(th)])
        r_end = rr + 0.018
        cutoff = np.array([[rr, 0.0]])

    r_mouth = float(inlet.get("r_mouth")) if inlet is not None else r_inner * 1.2

    limit = max(r_end, r_mouth, r_outer, r_inner) * 1.15
    if limit <= 0:
        limit = 0.1
    cx = 280.0
    cy = 326.0
    scale = 252.0 / limit

    def X(x):
        return cx + float(x) * scale

    def Y(y):
        return cy - float(y) * scale

    parts: List[str] = []
    parts.append(f'<rect x="0" y="0" width="560" height="620" fill="{_BG}"/>')
    parts.append(f'<text x="280" y="30" fill="{_TEXT}" font-size="18" font-weight="600" '
                 f'text-anchor="middle">{_esc(title)}</text>')

    # 蜗壳螺旋线（背景层）
    if spiral is not None:
        parts.append(_svg_polyline(spiral, X, Y, _AMBER, width=2.6))

    # 叶片吸/压力面 + 中弧线
    if impeller_blades:
        for b in get_blades(fan):
            mid = b.get("mid")
            suction = b.get("suction")
            pressure = b.get("pressure")
            if suction is not None and pressure is not None:
                poly = np.vstack([suction, pressure[::-1], suction[:1]])
                parts.append(_svg_polygon(poly, X, Y, _BLUE, 0.28, stroke=_BLUE, stroke_width=0.7))
            if mid is not None:
                parts.append(_svg_polyline(mid, X, Y, _CYAN, width=2.0, opacity=0.95))

    # 进风口（钟形口）外圆
    parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r_mouth * scale:.2f}" '
                 f'fill="none" stroke="{_GREEN}" stroke-width="1.8" '
                 f'stroke-dasharray="6,4" stroke-opacity="0.9"/>')

    # 外圆、内圆
    parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r_outer * scale:.2f}" '
                 f'fill="none" stroke="{_SILVER}" stroke-width="2"/>')
    parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r_inner * scale:.2f}" '
                 f'fill="none" stroke="{_STEEL}" stroke-width="1.5"/>')

    # 舌部点标记
    if cutoff is not None and len(cutoff) >= 1:
        px, py = float(cutoff[0, 0]), float(cutoff[0, 1])
        parts.append(f'<circle cx="{X(px):.2f}" cy="{Y(py):.2f}" r="5" fill="{_RED}" '
                     f'stroke="{_BG}" stroke-width="1.2"/>')
        parts.append(f'<text x="{X(px) + 10:.2f}" y="{Y(py) - 8:.2f}" fill="{_RED}" '
                     f'font-size="12">{_esc("舌部")}</text>')

    # 图例（底部横排，避免与蜗壳/叶轮重叠）
    parts.extend(_legend_block([
        (_AMBER, "蜗壳螺旋线", "line"),
        (_CYAN, "叶片中弧线", "line"),
        (_BLUE, "吸力/压力面", "fill"),
        (_SILVER, "外圆", "line"),
        (_STEEL, "内圆", "line"),
        (_GREEN, "进风口圆", "dash"),
        (_RED, "舌部点", "fill"),
    ], start_y=560.0))

    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 620" '
            'role="img" aria-label="' + _esc(title) + '">' + "".join(parts) + "</svg>")


# ---------------------------------------------------------------------------
# 笛卡尔图表公共部分（网格、坐标轴、刻度、标签）：pareto / curve 共用
# ---------------------------------------------------------------------------
def _cartesian_head(xlim, ylim, title, x_label, y_label,
                    width=720, height=460) -> Tuple[List[str], callable, callable]:
    ml, mr, mt, mb = 72, 24, 40, 56
    plot_w = width - ml - mr
    plot_h = height - mt - mb

    def X(x):
        return ml + (float(x) - xlim[0]) / (xlim[1] - xlim[0]) * plot_w

    def Y(y):
        return mt + (1.0 - (float(y) - ylim[0]) / (ylim[1] - ylim[0])) * plot_h

    parts: List[str] = []
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="{_BG}"/>')
    parts.append(f'<text x="{width / 2}" y="26" fill="{_TEXT}" font-size="17" font-weight="600" '
                 f'text-anchor="middle">{_esc(title)}</text>')

    for t in _nice_ticks(xlim[0], xlim[1]):
        px = X(t)
        parts.append(f'<line x1="{px:.2f}" y1="{mt}" x2="{px:.2f}" y2="{mt + plot_h}" '
                     f'stroke="{_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{px:.2f}" y="{mt + plot_h + 18}" fill="{_MUTED}" font-size="12" '
                     f'text-anchor="middle">{_fmt_num(t)}</text>')
    for t in _nice_ticks(ylim[0], ylim[1]):
        py = Y(t)
        parts.append(f'<line x1="{ml}" y1="{py:.2f}" x2="{ml + plot_w}" y2="{py:.2f}" '
                     f'stroke="{_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ml - 8}" y="{py + 4:.2f}" fill="{_MUTED}" font-size="12" '
                     f'text-anchor="end">{_fmt_num(t)}</text>')

    parts.append(f'<rect x="{ml}" y="{mt}" width="{plot_w}" height="{plot_h}" '
                 f'fill="none" stroke="{_AXIS}" stroke-width="1"/>')
    parts.append(f'<text x="{ml + plot_w / 2}" y="{height - 16}" fill="{_TEXT}" font-size="14" '
                 f'text-anchor="middle">{_esc(x_label)}</text>')
    parts.append(f'<text x="16" y="{mt + plot_h / 2}" fill="{_TEXT}" font-size="14" '
                 f'text-anchor="middle" transform="rotate(-90 16 {mt + plot_h / 2:.2f})">{_esc(y_label)}</text>')

    return parts, X, Y


# ---------------------------------------------------------------------------
# 2. Pareto 前沿
# ---------------------------------------------------------------------------
def _pareto_front(points: np.ndarray, maximize_x: bool, maximize_y: bool) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2:
        return pts
    # 去掉含 NaN 的行
    mask = np.all(np.isfinite(pts[:, :2]), axis=1)
    pts = pts[mask]
    s = pts[:, :2].copy()
    if not maximize_x:
        s[:, 0] = -s[:, 0]
    if not maximize_y:
        s[:, 1] = -s[:, 1]
    n = s.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        better = (s[:, 0] >= s[i, 0]) & (s[:, 1] >= s[i, 1]) & \
                 ((s[:, 0] > s[i, 0]) | (s[:, 1] > s[i, 1]))
        if np.any(better):
            keep[i] = False
    front = pts[keep]
    if len(front) > 1:
        front = front[np.argsort(front[:, 0])]
    return front


def pareto_svg(points: np.ndarray, x_label: str, y_label: str,
               maximize_x: bool = True, maximize_y: bool = True,
               title: str = "Pareto 前沿") -> str:
    """散点 + 非支配前沿折线高亮。

    参数
    ----
    points     : (N, 2) 目标值矩阵
    x_label    : x 轴标签
    y_label    : y 轴标签
    maximize_x : x 目标是否越大越好
    maximize_y : y 目标是否越大越好

    返回：SVG 字符串（viewBox 0 0 720 460）。
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) == 0:
        return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 460">'
                f'<rect width="720" height="460" fill="{_BG}"/>'
                f'<text x="360" y="230" fill="{_MUTED}" font-size="16" text-anchor="middle">'
                f'无数据</text></svg>')

    xs = pts[:, 0]
    ys = pts[:, 1]
    xlim = _pad_range(float(np.nanmin(xs)), float(np.nanmax(xs)))
    ylim = _pad_range(float(np.nanmin(ys)), float(np.nanmax(ys)))

    parts, X, Y = _cartesian_head(xlim, ylim, title, x_label, y_label)
    cid = _new_clip_id()

    body: List[str] = []
    body.append(f'<g clip-path="url(#{cid})">')
    r = 2.6
    for x, y in zip(xs, ys):
        if math.isfinite(x) and math.isfinite(y):
            body.append(f'<circle cx="{X(x):.2f}" cy="{Y(y):.2f}" r="{r}" '
                        f'fill="{_MUTED}" fill-opacity="0.55"/>')
    front = _pareto_front(pts, maximize_x, maximize_y)
    if len(front) >= 2:
        body.append(_svg_polyline(front[:, :2], X, Y, _PINK, width=3.0))
        for x, y in front[:, :2]:
            body.append(f'<circle cx="{X(x):.2f}" cy="{Y(y):.2f}" r="4.2" '
                        f'fill="{_PINK}" stroke="{_BG}" stroke-width="1.2"/>')
    body.append("</g>")

    parts.append(f'<defs><clipPath id="{cid}"><rect x="{72}" y="{40}" '
                 f'width="{720 - 72 - 24}" height="{460 - 40 - 56}"/></clipPath></defs>')
    parts.extend(body)
    parts.append(f'<line x1="540" y1="48" x2="558" y2="48" stroke="{_PINK}" stroke-width="3"/>')
    parts.append(f'<text x="564" y="52" fill="{_MUTED}" font-size="13">Pareto 前沿</text>')

    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 460" role="img">'
            + "".join(parts) + "</svg>")


# ---------------------------------------------------------------------------
# 3. 多曲线折线图
# ---------------------------------------------------------------------------
def curve_svg(x: np.ndarray, ys: Sequence[Tuple[str, np.ndarray]],
              x_label: str, y_label: str, title: str) -> str:
    """多曲线折线图（用于性能曲线 Q-Δp / Q-η 等）。

    参数
    ----
    x       : (N,) 共享横坐标
    ys      : [(label, y_array), ...] 若干条曲线
    x_label : 横轴标签
    y_label : 纵轴标签
    title   : 图表标题

    返回：SVG 字符串（viewBox 0 0 720 460）。
    """
    xa = np.asarray(x, dtype=float)
    if xa.ndim != 1 or len(xa) == 0:
        return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 460">'
                f'<rect width="720" height="460" fill="{_BG}"/>'
                f'<text x="360" y="230" fill="{_MUTED}" font-size="16" text-anchor="middle">'
                f'无数据</text></svg>')

    xmin = float(np.nanmin(xa))
    xmax = float(np.nanmax(xa))
    ymin = math.inf
    ymax = -math.inf
    for _, ya in ys:
        arr = np.asarray(ya, dtype=float).ravel()
        if len(arr):
            ymin = min(ymin, float(np.nanmin(arr)))
            ymax = max(ymax, float(np.nanmax(arr)))
    if not math.isfinite(ymin) or not math.isfinite(ymax):
        ymin, ymax = 0.0, 1.0

    xlim = _pad_range(xmin, xmax, 0.04)
    ylim = _pad_range(ymin, ymax, 0.08)

    parts, X, Y = _cartesian_head(xlim, ylim, title, x_label, y_label)
    cid = _new_clip_id()

    body: List[str] = []
    body.append(f'<g clip-path="url(#{cid})">')
    legend_items: List[Tuple[str, str]] = []
    for i, (label, ya) in enumerate(ys):
        arr = np.asarray(ya, dtype=float).ravel()
        color = _CURVE_COLORS[i % len(_CURVE_COLORS)]
        legend_items.append((color, label))
        if len(arr) == 0:
            continue
        pts = np.c_[xa, arr]
        body.append(_svg_polyline(pts, X, Y, color, width=2.2))
    body.append("</g>")

    parts.append(f'<defs><clipPath id="{cid}"><rect x="{72}" y="{40}" '
                 f'width="{720 - 72 - 24}" height="{460 - 40 - 56}"/></clipPath></defs>')
    parts.extend(body)

    # 图例（右上角横排外溢到空白区，下移避免与标题冲突）
    ly = 48.0
    for color, label in legend_items:
        parts.append(f'<line x1="540" y1="{ly - 4}" x2="558" y2="{ly - 4}" '
                     f'stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="564" y="{ly}" fill="{_MUTED}" font-size="13">{_esc(label)}</text>')
        ly += 20

    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 460" role="img">'
            + "".join(parts) + "</svg>")


# ---------------------------------------------------------------------------
# 4. 完整 HTML5 文档
# ---------------------------------------------------------------------------
def page_html(title: str, *svg_or_html: str) -> str:
    """把若干 SVG（或 HTML 片段）拼成完整 HTML5 文档（内联 CSS，深色主题）。

    用法：page_html("报告", blade_svg(...), curve_svg(...), "<table>...</table>")
    """
    cards: List[str] = []
    for item in svg_or_html:
        s = str(item).strip()
        if not s:
            continue
        if s.startswith("<svg"):
            cards.append(f'<figure class="card">{s}</figure>')
        elif s.startswith("<") is False:
            # 纯文本兜底
            cards.append(f'<div class="card"><pre>{_esc(s)}</pre></div>')
        else:
            cards.append(f'<div class="card">{s}</div>')
    body = "\n        ".join(cards) if cards else '<p class="muted">（无内容）</p>'

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0b1220;
    --panel: #111827;
    --border: #1f2937;
    --text: #e2e8f0;
    --muted: #94a3b8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", Roboto, sans-serif;
  }}
  header {{ margin-bottom: 20px; }}
  header h1 {{ margin: 0 0 6px; font-size: 22px; font-weight: 600; }}
  header p {{ margin: 0; color: var(--muted); font-size: 13px; }}
  .cards {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 20px;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    overflow-x: auto;
  }}
  .card h2 {{ margin: 0 0 12px; font-size: 16px; font-weight: 600; }}
  figure.card {{ margin: 0; }}
  svg {{ width: 100%; height: auto; display: block; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ border: 1px solid var(--border); padding: 6px 10px; text-align: left; }}
  th {{ color: var(--muted); font-weight: 500; background: #0f172a; }}
  .muted {{ color: var(--muted); }}
  .ok {{ color: #4ade80; }}
  .bad {{ color: #f87171; }}
</style>
</head>
<body>
<header>
  <h1>{_esc(title)}</h1>
</header>
<div class="cards">
        {body}
</div>
</body>
</html>
"""


__all__ = [
    "blade_svg",
    "volute_svg",
    "pareto_svg",
    "curve_svg",
    "page_html",
    "get_blades",
]