"""叶型参数化生成：中弧线 + 吸/压力面 + 多叶片装配 + 3D 展向扭转。

所有角度在 FanSpec 中以度保存（相对圆周切线方向），本模块内部统一转弧度。
约定：
- 叶片安装角 beta 相对"圆周切线方向"度量（度）。向后弯叶轮 0 < beta2 < 90，
  前弯叶轮 beta2 > 90。
- 第一片叶片从 +x 轴起始，叶轮绕 +theta 方向（逆时针）排布，r 从内径到外径单调递增。
- 在中弧线上任一点 (r, theta)，切向单位向量 t 与局部基 {e_r, e_theta} 满足：
      t = sin(beta)·e_r + cos(beta)·e_theta
  即切线全局方位角 phi = theta + 90° - beta。
  （e_theta = (-sinθ, cosθ) 为圆周方向，切线相对圆周方向向后倾斜 beta。）
  由 t 的分解可导出极坐标微分关系：dr/dθ = r·tan(beta)，即 dθ/dr = cot(beta)/r。

曲线类型：
- arc        单圆弧，用两端点切线法（圆过 P1、P2 且两端切线方向分别与 beta1/beta2 一致）
- log_spiral 对数螺旋，取平均安装角 beta_m=(beta1+beta2)/2, r=r1·exp(theta·tan(beta_m))
- bezier     三次贝塞尔，两控制点由端点切线方向确定，控制点距离取直弦长的 1/3
- c          C 型（前弯，beta2 > 90）：数值积分 dθ/dr = cot(β(r))/r，β(r) 线性 30°→β2'
- s          S 型（反曲，双曲率）：同一积分，但 β(r) 分段线性经 β_infl=90° 拐点
"""
from __future__ import annotations

import math

import numpy as np

from .core import (
    FanSpec,
    BladeCurve,
    Blade3D,
    deg2rad,
    CURVE_ARC,
    CURVE_LOG_SPIRAL,
    CURVE_BEZIER,
    CURVE_C,
    CURVE_S,
)

__all__ = [
    "build_blade",
    "build_blade_3d",
    "build_impeller",
    "blade_angle_distribution",
    "chord_length",
    "solidity",
    "build_volute",
    "build_inlet",
    "volute_metrics",
]


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _blade_angles_deg(pts: np.ndarray, tangent: np.ndarray) -> np.ndarray:
    """由中弧线点与切向单位向量计算 install angle beta（度）。

    beta = atan2(t·e_r, t·e_theta)。
    """
    r = np.hypot(pts[:, 0], pts[:, 1])
    erx = pts[:, 0] / r
    ery = pts[:, 1] / r
    etx = -ery  # e_theta = (-sinθ, cosθ) = (-y/r, x/r)
    ety = erx
    d_r = tangent[:, 0] * erx + tangent[:, 1] * ery
    d_t = tangent[:, 0] * etx + tangent[:, 1] * ety
    return np.rad2deg(np.arctan2(d_r, d_t))


def _log_spiral_camber(r1: float, r2: float, b1: float, b2: float, n: int):
    """对数螺旋中弧线，返回 (pts, beta_deg, tangent)。

    beta_m 为常数，r(theta)=r1*exp(theta*tan(beta_m))。
    """
    beta_m = 0.5 * (b1 + b2)
    tanm = math.tan(beta_m)
    if abs(tanm) < 1e-6:
        # β_m ≈ 0 或 π：对数螺旋退化为径向直线（避免除零/数值发散）
        r = np.linspace(r1, r2, n)
        pts = np.column_stack([r, np.zeros(n)])
        tangent = np.column_stack([np.zeros(n), np.ones(n)])
        beta_deg = np.full(n, float(np.rad2deg(beta_m)))
        return pts, beta_deg, tangent
    theta2 = math.log(r2 / r1) / tanm
    theta = np.linspace(0.0, theta2, n)
    r = r1 * np.exp(theta * tanm)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    pts = np.column_stack([x, y])

    # 切线（沿 theta 增方向）: t = dr/dθ · e_r + r · e_theta
    dr = tanm * r
    tx = dr * np.cos(theta) - r * np.sin(theta)
    ty = dr * np.sin(theta) + r * np.cos(theta)
    tn = np.hypot(tx, ty)
    tangent = np.column_stack([tx / tn, ty / tn])

    beta_deg = np.full(n, np.rad2deg(beta_m))
    return pts, beta_deg, tangent


def _outlet_blade_angle(px: float, py: float, cx: float, cy: float,
                        r1: float, psi1: float):
    """圆上候选点 (px,py) 处的 install angle beta 与该点极角 theta。"""
    psi = math.atan2(py - cy, px - cx)
    delta = (psi - psi1) % (2.0 * math.pi)
    if delta > math.pi:
        delta -= 2.0 * math.pi
    sgn = 1.0 if delta >= 0.0 else -1.0
    # 沿行进方向的单位切线（增加 psi -> (-sin, cos)，反之取反）
    tx = -sgn * math.sin(psi)
    ty = sgn * math.cos(psi)
    r = math.hypot(px, py)
    erx, ery = px / r, py / r
    etx, ety = -py / r, px / r
    beta = math.atan2(tx * erx + ty * ery, tx * etx + ty * ety)
    theta = math.atan2(py, px)
    return beta, theta


def _arc_camber(r1: float, r2: float, b1: float, b2: float, n: int):
    """单圆弧中弧线，返回 (pts, beta_deg, tangent)。

    端点切线法：
      曲率半径 rho = (r2^2 - r1^2) / (2·(r2·cos(beta2) - r1·cos(beta1)))
      圆心   C     = (r1 - rho·cos(beta1), rho·sin(beta1))
    由 law of cosines 在三角形 O-P-C 中导出（∠OPC = beta）。
    出点 P2 取圆弧与出口圆 r=r2 的两个交点中 install angle 最接近 beta2 者。
    退化（分母≈0 / 无实交点）时回退到对数螺旋。
    """
    denom = r2 * math.cos(b2) - r1 * math.cos(b1)
    if abs(denom) < 1e-14:
        return _log_spiral_camber(r1, r2, b1, b2, n)

    rho = (r2 * r2 - r1 * r1) / (2.0 * denom)
    r_arc = abs(rho)
    cx = r1 - rho * math.cos(b1)
    cy = rho * math.sin(b1)

    psi1 = math.atan2(0.0 - cy, r1 - cx)  # 起点对应的极角（相对圆心）

    d = math.hypot(cx, cy)
    if d < 1e-14:
        return _log_spiral_camber(r1, r2, b1, b2, n)

    # 圆 (O, r2) 与圆 (C, r_arc) 的交点
    a = (r2 * r2 + d * d - r_arc * r_arc) / (2.0 * d)
    h2 = r2 * r2 - a * a
    if h2 < 0.0:
        h2 = 0.0
    h = math.sqrt(h2)
    ux, uy = cx / d, cy / d
    mx, my = a * ux, a * uy
    px, py = -uy, ux
    candidates = [(mx + h * px, my + h * py), (mx - h * px, my - h * py)]

    # 选 install angle 最接近 beta2 者（并轻微偏好逆时针卷角）
    best = None
    for (qxp, qyp) in candidates:
        beta_c, theta_c = _outlet_blade_angle(qxp, qyp, cx, cy, r1, psi1)
        score = abs(beta_c - b2)
        tie = 0.0 if theta_c >= 0.0 else 1e-3
        if best is None or (score, tie) < (best[0], best[1]):
            best = (score, tie, qxp, qyp)
    _, _, p2x, p2y = best

    psi2 = math.atan2(p2y - cy, p2x - cx)
    dpsi = (psi2 - psi1) % (2.0 * math.pi)
    if dpsi > math.pi:
        dpsi -= 2.0 * math.pi
    psi_end = psi1 + dpsi
    psi = np.linspace(psi1, psi_end, n)

    x = cx + r_arc * np.cos(psi)
    y = cy + r_arc * np.sin(psi)
    pts = np.column_stack([x, y])

    sgn = 1.0 if dpsi >= 0.0 else -1.0
    tx = -sgn * np.sin(psi)
    ty = sgn * np.cos(psi)
    tangent = np.column_stack([tx, ty])

    beta_deg = _blade_angles_deg(pts, tangent)
    return pts, beta_deg, tangent


def _bezier_camber(r1: float, r2: float, b1: float, b2: float, n: int):
    """三次贝塞尔中弧线，返回 (pts, beta_deg, tangent)。

    端点 P0=(r1,0), P3=(r2, theta2)；theta2 用对数螺旋的卷角作参考。
    控制点：P1 = P0 + (chord/3)·t0, P2 = P3 - (chord/3)·t3，
    其中 t0、t3 为两端切线方向单位向量（方位角 phi = theta + 90° - beta）。
    """
    beta_m = 0.5 * (b1 + b2)
    tanm = math.tan(beta_m)
    if abs(tanm) < 1e-12:
        return _log_spiral_camber(r1, r2, b1, b2, n)
    theta2 = math.log(r2 / r1) / tanm

    p0 = np.array([r1, 0.0])
    p3 = np.array([r2 * math.cos(theta2), r2 * math.sin(theta2)])

    phi1 = 0.0 + math.pi / 2.0 - b1
    phi2 = theta2 + math.pi / 2.0 - b2
    t0 = np.array([math.cos(phi1), math.sin(phi1)])
    t3 = np.array([math.cos(phi2), math.sin(phi2)])

    chord = float(np.linalg.norm(p3 - p0))
    p1 = p0 + (chord / 3.0) * t0
    p2 = p3 - (chord / 3.0) * t3

    s = np.linspace(0.0, 1.0, n)
    s2 = s * s
    one = 1.0 - s
    one2 = one * one

    # B(s)
    x = (one2 * one) * p0[0] + 3.0 * one2 * s * p1[0] + 3.0 * one * s2 * p2[0] + s2 * s * p3[0]
    y = (one2 * one) * p0[1] + 3.0 * one2 * s * p1[1] + 3.0 * one * s2 * p2[1] + s2 * s * p3[1]
    pts = np.column_stack([x, y])

    # B'(s)
    dx = (3.0 * one2 * (p1[0] - p0[0]) + 6.0 * one * s * (p2[0] - p1[0])
          + 3.0 * s2 * (p3[0] - p2[0]))
    dy = (3.0 * one2 * (p1[1] - p0[1]) + 6.0 * one * s * (p2[1] - p1[1])
          + 3.0 * s2 * (p3[1] - p2[1]))
    tn = np.hypot(dx, dy)
    tangent = np.column_stack([dx / tn, dy / tn])

    beta_deg = _blade_angles_deg(pts, tangent)
    return pts, beta_deg, tangent


# ---------------------------------------------------------------------------
# C 型 / S 型：数值积分 dθ/dr = cot(β(r))/r = 1/(r·tan(β(r)))
# ---------------------------------------------------------------------------
def _cot(beta: float) -> float:
    """cot(beta) = cos/sin，对 β→0/π（sin≈0）做带符号大值稳健处理（避免除零）。"""
    b = float(beta)
    s = math.sin(b)
    c = math.cos(b)
    if abs(s) < 1e-14:
        return 1e14 if c > 0.0 else -1e14
    return c / s


def _rk4_integrate_theta(beta_r, r1: float, r2: float, n_steps: int):
    """四阶 Runge–Kutta 积分 dθ/dr = cot(β(r))/r，θ(r1)=0。

    beta_r: 接受标量半径，返回弧度 β。返回 (r_dense, theta_dense)，r 单调递增。
    """
    n_steps = max(int(n_steps), 2000)
    h = (r2 - r1) / n_steps
    rs = np.empty(n_steps + 1)
    ys = np.empty(n_steps + 1)
    rs[0] = r1
    ys[0] = 0.0
    r = r1
    y = 0.0
    for i in range(n_steps):
        k1 = _cot(beta_r(r)) / r
        k2 = _cot(beta_r(r + 0.5 * h)) / (r + 0.5 * h)
        k3 = _cot(beta_r(r + 0.5 * h)) / (r + 0.5 * h)
        k4 = _cot(beta_r(r + h)) / (r + h)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        r = r + h
        rs[i + 1] = r
        ys[i + 1] = y
    return rs, ys


def _beta_fn_c_s(kind: str, b1: float, b2: float, r1: float, r2: float):
    """返回 β(r)（弧度）标量/数组兼容函数，用于 C/S 型中弧线。

    C 型：β(r) = β1 + (β2' − β1)·(r−r1)/(r2−r1)，β2' = β2（若 β2>90°）否则 β2+90°。
    S 型：分段线性经 β_infl=90° 拐点（r_mid=(r1+r2)/2）。
    """
    if kind == CURVE_C:
        b2p = b2 if b2 > math.pi / 2.0 else b2 + math.pi / 2.0

        def beta_r(rr):
            return b1 + (b2p - b1) * (np.asarray(rr, dtype=float) - r1) / (r2 - r1)

        return beta_r

    r_mid = 0.5 * (r1 + r2)
    b_infl = math.pi / 2.0

    def beta_r(rr):
        rr = np.asarray(rr, dtype=float)
        lo = b1 + (b_infl - b1) * (rr - r1) / (r_mid - r1)
        hi = b_infl + (b2 - b_infl) * (rr - r_mid) / (r2 - r_mid)
        return np.where(rr <= r_mid, lo, hi)

    return beta_r


def _tangent_from_beta(theta: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """由极角 theta 与局部安装角 beta（弧度）构造切向单位向量 t = sinβ·e_r + cosβ·e_θ。"""
    er = np.column_stack([np.cos(theta), np.sin(theta)])
    et = np.column_stack([-np.sin(theta), np.cos(theta)])
    s = np.sin(beta)[:, None]
    c = np.cos(beta)[:, None]
    return s * er + c * et


def _numeric_camber(fan: FanSpec, b1_deg: float, b2_deg: float, n: int, kind: str):
    """C/S 型中弧线（数值积分），返回 (pts, beta_deg, tangent)。

    步骤：RK4 积分 dθ/dr = cot(β(r))/r（≥2000 步）→ 按半径线性重采样到 n 点 →
          以点坐标给出 (r,θ)，再由 β(r) 解析构造切线（与约定 t = sinβ·e_r + cosβ·e_θ 一致）。
    """
    n = max(int(n), 2)
    r1 = fan.inner_diameter / 2.0
    r2 = fan.outer_diameter / 2.0
    b1 = deg2rad(b1_deg)
    b2 = deg2rad(b2_deg)

    beta_r = _beta_fn_c_s(kind, b1, b2, r1, r2)
    n_steps = 8000
    r_dense, theta_dense = _rk4_integrate_theta(beta_r, r1, r2, n_steps)

    r_out = np.linspace(r1, r2, n)
    theta_out = np.interp(r_out, r_dense, theta_dense)

    x = r_out * np.cos(theta_out)
    y = r_out * np.sin(theta_out)
    pts = np.column_stack([x, y])

    beta_out = np.asarray(beta_r(r_out), dtype=float)
    tangent = _tangent_from_beta(theta_out, beta_out)
    beta_deg = np.rad2deg(beta_out)
    return pts, beta_deg, tangent


def _c_camber(fan: FanSpec, b1_deg: float, b2_deg: float, n: int):
    return _numeric_camber(fan, b1_deg, b2_deg, n, CURVE_C)


def _s_camber(fan: FanSpec, b1_deg: float, b2_deg: float, n: int):
    return _numeric_camber(fan, b1_deg, b2_deg, n, CURVE_S)


def _camber_xy(fan: FanSpec, b1_deg: float, b2_deg: float, n: int):
    """按 curve_type 生成中弧线，返回 (pts (N,2), beta_deg (N,), tangent (N,2))。

    beta1/beta2 以度显式传入（供 3D 展向扭转按层覆盖角度复用）。
    """
    n = max(int(n), 2)
    r1 = fan.inner_diameter / 2.0
    r2 = fan.outer_diameter / 2.0
    b1 = deg2rad(b1_deg)
    b2 = deg2rad(b2_deg)

    ct = fan.curve_type
    if ct == CURVE_ARC:
        return _arc_camber(r1, r2, b1, b2, n)
    if ct == CURVE_LOG_SPIRAL:
        return _log_spiral_camber(r1, r2, b1, b2, n)
    if ct == CURVE_C:
        return _c_camber(fan, b1_deg, b2_deg, n)
    if ct == CURVE_S:
        return _s_camber(fan, b1_deg, b2_deg, n)
    # 默认（含 CURVE_BEZIER 及未知值）按贝塞尔处理，保证不出错
    return _bezier_camber(r1, r2, b1, b2, n)


def _camber_line(fan: FanSpec, n_points: int):
    """生成中弧线（用 fan.inlet_angle/outlet_angle），返回 (pts, beta_deg, tangent)。"""
    return _camber_xy(fan, fan.inlet_angle, fan.outlet_angle, n_points)


def _section_points(fan: FanSpec, beta1: float, beta2: float,
                    n_points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """单个 2D 截面：返回 (camber (N,2), suction (N,2), pressure (N,2))，均按半径从小到大。

    吸/压力面 = 中弧线 ± (blade_thickness/2)·n，n = 切线逆时针转 90° 的单位法线。
    """
    pts, _beta, tangent = _camber_xy(fan, float(beta1), float(beta2), int(n_points))

    nrm = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    half_t = 0.5 * fan.blade_thickness

    suction = pts - half_t * nrm
    pressure = pts + half_t * nrm
    return pts, suction, pressure


# ---------------------------------------------------------------------------
# 公开接口
# ---------------------------------------------------------------------------
def build_blade(fan: FanSpec, n_points: int = 161) -> BladeCurve:
    """生成单个叶片（中弧线 + 吸/压力面），从内径到外径按半径递增排列。

    points  : (N,2) 中弧线
    suction : 中弧线 - (t/2)·n   （背向旋转方向的吸力面）
    pressure: 中弧线 + (t/2)·n   （面向旋转方向的压力面）
    其中 n = 逆时针旋转 90° 后的单位法线。
    """
    pts, suction, pressure = _section_points(
        fan, fan.inlet_angle, fan.outlet_angle, n_points)
    return BladeCurve(points=pts, suction=suction, pressure=pressure)


def build_blade_3d(fan: FanSpec, n_span: int = 5, n_points: int = 81) -> Blade3D:
    """生成 3D 叶片的展向截面网格（展向线性扭转）。

    spans   : (M,) 归一化 s ∈ [0,1]；0 = 轮毂/后盘侧，1 = 前盘/集流器侧。
    第 i 层：beta1_i = inlet_angle + twist_angle·s_i；beta2_i = outlet_angle + twist_angle·s_i。
    每层由 _section_points 生成 2D 截面，再抬升 z = s_i·blade_width 组装为 (M,N,3)。
    返回 Blade3D(spans, camber, pressure, suction)。
    """
    n_span = max(int(n_span), 2)
    n_points = max(int(n_points), 2)
    spans = np.linspace(0.0, 1.0, n_span)
    m = spans.shape[0]

    camber = np.empty((m, n_points, 3), dtype=float)
    pressure = np.empty((m, n_points, 3), dtype=float)
    suction = np.empty((m, n_points, 3), dtype=float)

    for i, s in enumerate(spans):
        b1 = fan.inlet_angle + fan.twist_angle * s
        b2 = fan.outlet_angle + fan.twist_angle * s
        pts, suc, pre = _section_points(fan, b1, b2, n_points)
        z = float(s * fan.blade_width)
        camber[i] = np.column_stack([pts, np.full(n_points, z)])
        pressure[i] = np.column_stack([pre, np.full(n_points, z)])
        suction[i] = np.column_stack([suc, np.full(n_points, z)])

    return Blade3D(spans=spans, camber=camber, pressure=pressure, suction=suction)


def build_impeller_3d(fan: FanSpec, n_span: int = 5, n_points: int = 81) -> list[Blade3D]:
    """生成全部 Z 片叶片的 3D 网格（绕 z 轴均匀旋转 2π/Z）。"""
    z = int(fan.blade_count)
    base = build_blade_3d(fan, n_span, n_points)
    blades: list[Blade3D] = []
    for k in range(z):
        ang = 2.0 * math.pi * k / z
        c, s = math.cos(ang), math.sin(ang)
        rot3 = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        blades.append(Blade3D(
            spans=base.spans.copy(),
            camber=base.camber @ rot3.T,
            pressure=base.pressure @ rot3.T,
            suction=base.suction @ rot3.T,
        ))
    return blades


def build_impeller(fan: FanSpec, n_points: int = 161) -> list[BladeCurve]:
    """生成全部 Z 片叶片，每片绕中心均匀旋转 2π/Z。"""
    z = int(fan.blade_count)
    base = build_blade(fan, n_points)
    blades: list[BladeCurve] = []
    for k in range(z):
        ang = 2.0 * math.pi * k / z
        c, s = math.cos(ang), math.sin(ang)
        rot = np.array([[c, -s], [s, c]])
        pts = base.points @ rot.T
        suction = base.suction @ rot.T if base.suction is not None else None
        pressure = base.pressure @ rot.T if base.pressure is not None else None
        blades.append(BladeCurve(points=pts, suction=suction, pressure=pressure))
    return blades


def blade_angle_distribution(fan: FanSpec, n_points: int = 161):
    """返回 (半径数组 r, 安装角 beta(r) 数组(度))，供角度—半径曲线展示。"""
    pts, beta_deg, _tangent = _camber_line(fan, n_points)
    r = np.hypot(pts[:, 0], pts[:, 1])
    return r, beta_deg


def _arc_length(pts: np.ndarray) -> float:
    d = np.diff(pts, axis=0)
    return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


def chord_length(fan: FanSpec) -> float:
    """估算叶片弦长（r1 到 r2 的中弧线弧长，分段求和近似）。"""
    pts, _, _ = _camber_line(fan, 200)
    return _arc_length(pts)


def solidity(fan: FanSpec) -> float:
    """稠度 sigma = Z·chord / (2π·r_mid)，r_mid=(r1+r2)/2。"""
    r1 = fan.inner_diameter / 2.0
    r2 = fan.outer_diameter / 2.0
    r_mid = 0.5 * (r1 + r2)
    return float(fan.blade_count) * chord_length(fan) / (2.0 * math.pi * r_mid)


# ---------------------------------------------------------------------------
# 蜗壳（对数螺旋外壁）与集流器（进风口钟形口）
# ---------------------------------------------------------------------------
_VOLUTE_TARGET_AREA_RATIO = 4.0    # 蜗壳出口/舌部面积比目标（落在 3~6 区间）
_VOLUTE_SWEEP_RAD = 2.0 * math.pi  # 螺旋绕角 360°


def _volute_params(fan: FanSpec):
    """计算蜗壳对数螺旋的关键参数。

    返回 (r0, r_end, theta_max, tan_alpha, alpha_deg, area_ratio)：
    - r0        : 起始半径（舌部间隙外沿）r0 = D2/2 + cut_off_gap
    - r_end     : 出口半径 r_end = D2/2 + area_ratio·cut_off_gap
    - theta_max : 螺旋绕角（弧度）
    - tan_alpha : 螺旋角 α 的正切，ln(r_end/r0)/theta_max
    - alpha_deg : 扩张角（度）
    - area_ratio: 面积比 A_exit/A_throat = (r_end - D2/2)/cut_off_gap
    """
    r2 = fan.outer_diameter / 2.0
    gap = max(float(fan.cut_off_gap), 1e-9)
    r0 = r2 + gap
    r_end = r2 + _VOLUTE_TARGET_AREA_RATIO * gap
    theta_max = _VOLUTE_SWEEP_RAD
    tan_alpha = math.log(r_end / r0) / theta_max
    alpha_deg = math.degrees(math.atan(tan_alpha))
    area_ratio = (r_end - r2) / gap
    return r0, r_end, theta_max, tan_alpha, alpha_deg, area_ratio


def build_volute(fan: FanSpec, n_points: int = 240) -> dict:
    """生成蜗壳对数螺旋外壁型线（离散坐标）。

    型线：r(θ) = r0·exp(θ·tan α)，θ 从舌部(0°) 绕 360°；r0 = D2/2 + cut_off_gap。
    螺旋角 α 由目标面积比 4（落在 3~6 区间）反解，使蜗壳在 360° 内扩张到合理出口面积。

    返回 dict：
        points           : (N,2) 蜗壳外壁型线点（对数螺旋）
        cutoff           : (2,)  舌部点坐标（位于 θ=0，即 +x 轴）
        r_start          : 起始半径 r0 [m]
        r_end            : 出口半径 [m]
        tongue_angle_deg : 舌部位置角 [deg]（0°，即 +x 轴）
        area_ratio       : 面积比 A_exit/A_throat
    """
    n = max(int(n_points), 3)
    r0, r_end, theta_max, tan_alpha, _alpha_deg, area_ratio = _volute_params(fan)
    theta = np.linspace(0.0, theta_max, n)
    r = r0 * np.exp(theta * tan_alpha)
    points = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
    cutoff = np.array([r0, 0.0], dtype=float)
    return {
        "points": points,
        "cutoff": cutoff,
        "r_start": float(r0),
        "r_end": float(r_end),
        "tongue_angle_deg": 0.0,
        "area_ratio": float(area_ratio),
    }


def build_inlet(fan: FanSpec, n_points: int = 80) -> dict:
    """生成进风口/集流器钟形口轮廓（轴向剖面）。

    入口（喉口）半径 = D1/2，钟形口外缘半径略大于叶轮内径（1.2×喉口半径），
    用四分之一圆弧作为渐缩（沿气流方向收敛）过渡段。

    返回 dict：
        curve   : (N,2) 轴向剖面点 (r, z)，z 从 0（喉口/叶轮侧）到 z_len（钟形口外缘）
        r_in    : 喉口半径 [m]
        r_mouth : 钟形口外缘半径 [m]
        z_len   : 钟形口轴向长度 [m]
    """
    n = max(int(n_points), 3)
    r_in = fan.inner_diameter / 2.0
    R = 0.2 * r_in  # 钟形口圆角半径
    r_mouth = r_in + R
    phi = np.linspace(0.0, math.pi / 2.0, n)
    r = r_in + R * (1.0 - np.cos(phi))
    z = R * np.sin(phi)
    curve = np.column_stack([r, z])
    return {"curve": curve, "r_in": float(r_in), "r_mouth": float(r_mouth), "z_len": float(R)}


def volute_metrics(fan: FanSpec) -> dict:
    """返回蜗壳关键量：扩张角、面积比、舌部半径、出口面积（供 UI/报告展示）。"""
    r0, r_end, _theta_max, _tan_alpha, alpha_deg, area_ratio = _volute_params(fan)
    r2 = fan.outer_diameter / 2.0
    gap = max(float(fan.cut_off_gap), 1e-9)
    return {
        "expansion_angle_deg": float(alpha_deg),
        "area_ratio": float(area_ratio),
        "tongue_radius": float(r0),
        "exit_area": float(fan.volute_width * (r_end - r2)),
        "throat_area": float(fan.volute_width * gap),
        "r_start": float(r0),
        "r_end": float(r_end),
    }