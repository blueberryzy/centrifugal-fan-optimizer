"""一维离心风扇气动性能模型。

采用透平机械欧拉方程（Euler）计算理论全压升，并用滑移系数与经验水力
效率（高斯型设计点模型 + 入射损失）折算实际全压升、静压与轴功率。
仅依赖 numpy 与标准库；单位约定见 ``fan.core``（全部 SI）。

模型概览
--------
1. 周速         u = pi * D * n / 60
2. 子午速度     c_m = Q / (pi * D * b)
3. 理论出口切向速度（无滑移） c_u2_inf = u2 - c_m2 / tan(beta2)
4. 滑移系数     sigma（Wiesner，异常时回退 Stodola）
5. 理论全压升   dp_t_th = rho * (u2 * c_u2 - u1 * c_u1)，入口无预旋 c_u1 = 0
6. 水力效率     eta_h = eta_max * exp(-((phi - phi_d)/w)^2) * f_Z * eta_inc
7. 实际全压/静压/轴功率/效率/比转速。
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from .core import FanSpec, OperatingPoint, PerformanceResult, deg2rad

# ---------------------------------------------------------------------------
# 经验模型常数
# ---------------------------------------------------------------------------
_ETA_MAX_LO = 0.60      # 向后弯叶片峰值水力效率下界
_ETA_MAX_HI = 0.72      # 峰值水力效率上界
_PHI_D_LO = 0.15        # 设计流量系数下界（对应较小出口角）
_PHI_D_HI = 0.30        # 设计流量系数上界（对应接近径向出口）
_W = 0.16               # 效率曲线特征宽度 w
_K_INC = 0.35           # 入射损失强度系数
_EPS = 1e-12


def _clamp(x: float, lo: float, hi: float) -> float:
    """把 x 限制在 [lo, hi]。"""
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _fin(x: float) -> float:
    """把 None/NaN/Inf 替换为 0.0，防止数值外泄。"""
    if x is None:
        return 0.0
    x = float(x)
    return x if math.isfinite(x) else 0.0


def _design_phi(beta2_deg: float) -> float:
    """按出口角几何估算设计流量系数 phi_d。

    出口角越大越接近径向，设计流量系数越高：beta2 ∈ [40°, 90°] 线性映射到
    [0.15, 0.30]，超出范围 clamp。
    """
    phi = _PHI_D_LO + (_PHI_D_HI - _PHI_D_LO) * (beta2_deg - 40.0) / 50.0
    return _clamp(phi, _PHI_D_LO, _PHI_D_HI)


def _eta_max(beta2_deg: float) -> float:
    """峰值水力效率：向后弯适中角度最高，出口角增大（接近径向/前弯）略降。"""
    eta = _ETA_MAX_HI - (_ETA_MAX_HI - _ETA_MAX_LO) * (beta2_deg - 40.0) / 50.0
    return _clamp(eta, _ETA_MAX_LO, _ETA_MAX_HI)


def _blade_count_factor(Z: int) -> float:
    """叶片数修正：Z 过少则稠度不足、效率略降；Z >= 12 基本饱和。"""
    if Z <= 0:
        return 0.0
    return _clamp(0.82 + 0.18 * (Z / 12.0), 0.80, 1.0)


def _slip_factor(beta2_rad: float, Z: int) -> float:
    """滑移系数 sigma：优先 Wiesner 公式，Z 过小导致异常时回退 Stodola。"""
    sin_b2 = math.sin(beta2_rad)
    if sin_b2 <= 0.0:
        return 1.0
    if Z <= 0:
        return 0.3
    # Wiesner: sigma = 1 - sqrt(sin(beta2)) / Z^0.7
    wiesner = 1.0 - math.sqrt(sin_b2) / (Z ** 0.7)
    if 0.3 <= wiesner <= 0.95:
        return wiesner
    # 异常（Z 过小）时回退 Stodola: sigma = 1 - pi*sin(beta2)/Z
    stodola = 1.0 - math.pi * sin_b2 / Z
    return _clamp(stodola, 0.3, 0.95)


def predict(fan: FanSpec, op: OperatingPoint,
            flow: Optional[float] = None) -> PerformanceResult:
    """计算单个工况点的气动性能。

    参数
    ----
    fan  : FanSpec         叶轮几何
    op   : OperatingPoint  运行工况
    flow : float | None    评估流量 [m^3/s]；None 时取 op.design_flow

    返回
    ----
    PerformanceResult：填充气动字段；声学字段保持 0。
    """
    Q = op.design_flow if flow is None else float(flow)
    if not math.isfinite(Q):
        Q = 0.0
    if Q < 0.0:
        Q = 0.0

    D2 = float(fan.outer_diameter)
    D1 = float(fan.inner_diameter)
    b = float(fan.blade_width)
    Z = int(fan.blade_count)
    beta1 = float(fan.inlet_angle)
    beta2 = float(fan.outlet_angle)
    n = float(op.rotational_speed)
    rho = float(op.rho) if (op.rho is not None and op.rho > 0) else 1.2

    perf = PerformanceResult()
    perf.flow_rate = _fin(Q)
    detail: Dict[str, float] = {}

    # 1) 周速
    u2 = math.pi * D2 * n / 60.0
    u1 = math.pi * D1 * n / 60.0

    # 2) 子午速度（带除零保护）
    area2 = math.pi * D2 * b
    area1 = math.pi * D1 * b
    c_m2 = Q / area2 if area2 > _EPS else 0.0
    c_m1 = Q / area1 if area1 > _EPS else 0.0

    beta2_rad = deg2rad(beta2)

    # 3) 理论出口切向速度（无滑移）；tan(beta2) 接近 0 时退化保护
    tan_b2 = math.tan(beta2_rad)
    if abs(tan_b2) < 1e-6:
        cu2_inf = u2
    else:
        cu2_inf = u2 - c_m2 / tan_b2

    # 4) 滑移系数与入口预旋
    sigma = _slip_factor(beta2_rad, Z)
    cu2 = sigma * cu2_inf
    cu1 = 0.0  # 入口无预旋

    # 5) 理论全压升（欧拉方程）
    dp_t_th = rho * (u2 * cu2 - u1 * cu1)
    if dp_t_th < 0.0:
        dp_t_th = 0.0

    # 6) 流量系数与效率模型
    phi = c_m2 / u2 if u2 > _EPS else 0.0
    phi_d = _design_phi(beta2)
    eta_max = _eta_max(beta2)
    fz = _blade_count_factor(Z)

    # 高斯型设计点模型
    exp_arg = ((phi - phi_d) / _W) ** 2
    eta_gauss = math.exp(-exp_arg) if exp_arg < 700.0 else 0.0

    # 入射损失：c_m1 相对设计值的偏离（设计流量下为零）
    c_m1_d = op.design_flow / area1 if (area1 > _EPS and op.design_flow > 0) else 0.0
    if c_m1_d > _EPS:
        rel_inc = (c_m1 - c_m1_d) / c_m1_d
        eta_inc = _clamp(1.0 - _K_INC * rel_inc * rel_inc, 0.0, 1.0)
    else:
        eta_inc = 1.0

    eta_h = _clamp(eta_max * eta_gauss * fz * eta_inc, 0.01, 0.95)

    # 7) 实际全压、静压、功率、比转速
    dp_t = dp_t_th * eta_h
    c_out = c_m2 * 1.2                 # 简化出口速度
    dp_dyn = 0.5 * rho * c_out * c_out
    dp_s = dp_t - dp_dyn
    if dp_s < 0.0:
        dp_s = 0.0

    p_hyd = dp_t * Q
    p_shaft = p_hyd / eta_h if eta_h > _EPS else 0.0

    if dp_t > _EPS and rho > _EPS:
        ns = n * math.sqrt(Q) / ((dp_t / rho) ** 0.75)
    else:
        ns = 0.0

    # 写入结果（声学字段留 0）
    perf.total_pressure = _fin(dp_t)
    perf.static_pressure = _fin(dp_s)
    perf.shaft_power = _fin(p_shaft)
    perf.hydraulic_power = _fin(p_hyd)
    perf.efficiency = _fin(eta_h)
    perf.specific_speed = _fin(ns)
    perf.sound_power_level = 0.0
    perf.sound_pressure_level_1m = 0.0
    perf.bpf_hz = 0.0

    # 中间量写入 detail（英文小写 + 下划线）
    perf.detail.update({
        "u2": _fin(u2),
        "u1": _fin(u1),
        "c_m2": _fin(c_m2),
        "c_m1": _fin(c_m1),
        "cu2_inf": _fin(cu2_inf),
        "cu2": _fin(cu2),
        "sigma": _fin(sigma),
        "dp_t_th": _fin(dp_t_th),
        "phi": _fin(phi),
        "phi_design": _fin(phi_d),
        "eta_max": _fin(eta_max),
        "w": float(_W),
        "eta_gauss": _fin(eta_gauss),
        "blade_count_factor": _fin(fz),
        "incidence_factor": _fin(eta_inc),
        "eta_h": _fin(eta_h),
        "c_out": _fin(c_out),
        "dynamic_head": _fin(dp_dyn),
    })

    return perf


def perf_curve(fan: FanSpec, op: OperatingPoint,
               flows: np.ndarray) -> Dict[str, np.ndarray]:
    """计算一组流量点下的性能曲线（阻塞流量 Q=0 到约 1.5~2 倍设计流量）。

    返回
    ----
    {"flows", "total_pressure", "static_pressure", "power", "efficiency"}
    各为与输入等长的 numpy 数组。
    """
    flows = np.atleast_1d(np.asarray(flows, dtype=float))
    n_pts = flows.shape[0]

    total = np.empty(n_pts)
    static = np.empty(n_pts)
    power = np.empty(n_pts)
    eff = np.empty(n_pts)

    for i in range(n_pts):
        p = predict(fan, op, float(flows[i]))
        total[i] = p.total_pressure
        static[i] = p.static_pressure
        power[i] = p.shaft_power
        eff[i] = p.efficiency

    return {
        "flows": flows,
        "total_pressure": total,
        "static_pressure": static,
        "power": power,
        "efficiency": eff,
    }


__all__ = ["predict", "perf_curve"]
