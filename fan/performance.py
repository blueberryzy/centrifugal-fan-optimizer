"""统一评估入口：几何参数 + 工况 -> 性能 + 噪音（一次前向评估）。"""
from __future__ import annotations

from typing import Optional

from .core import FanSpec, OperatingPoint, PerformanceResult
from . import aerodynamics
from . import acoustics


def evaluate(fan: FanSpec, op: OperatingPoint, flow: Optional[float] = None) -> PerformanceResult:
    """给定几何与工况，返回性能 + 声学结果。

    参数
    ----
    fan : FanSpec         叶轮几何
    op  : OperatingPoint  运行工况（含设计流量/风压与噪音预算）
    flow: float | None    评估点流量；None 时取 op.design_flow

    返回
    ----
    PerformanceResult 已同时填充气动与声学字段。
    """
    perf = aerodynamics.predict(fan, op, flow)

    ac = acoustics.predict(fan, op, perf)
    perf.sound_power_level = float(ac.get("sound_power_level", 0.0))
    perf.sound_pressure_level_1m = float(ac.get("sound_pressure_level_1m", 0.0))
    perf.bpf_hz = float(ac.get("bpf_hz", 0.0))
    # 声学分项并入 detail
    for k, v in ac.items():
        if isinstance(v, (int, float)):
            perf.detail[k] = float(v)
    return perf


def evaluate_with_metrics(fan: FanSpec, op: OperatingPoint,
                          flow: Optional[float] = None) -> dict:
    """evaluate 的便捷版：直接返回指标字典（供优化器/UI 使用）。"""
    perf = evaluate(fan, op, flow)
    m = perf.as_metrics()
    m["valid"] = len(fan.validate()) == 0
    return m


def delivered_capacity(fan: FanSpec, op: OperatingPoint,
                        flow_span: tuple = (0.05, 3.0), n_scan: int = 48):
    """同转速下满足约束的最大可送达流量 Q*（优化目标的核心）。

    对同一几何在固定转速下扫描一组流量点，找出满足以下约束的最大流量：
    - 静压 >= op.design_pressure（必须达到要求风压）
    - 1m 声压级 <= op.max_sound_level（噪音预算，若为 None 则不约束）
    - 效率 >= op.min_efficiency（若为 None 则不约束）

    返回 (Q*, metrics, feasible)：
    - 若存在可行工作点，Q*>0，metrics 为相应指标字典（其 flow_rate 即 Q*）；
    - 否则 Q*=0、metrics=None、feasible=False。

    这使"同转速、同噪音下风量最大化"成为良定义的优化目标。
    """
    import numpy as np
    q_nom = max(op.design_flow, 1e-6)
    qs = np.linspace(flow_span[0] * q_nom, flow_span[1] * q_nom, n_scan)
    best_q, best_m = 0.0, None
    for q in qs:
        m = evaluate_with_metrics(fan, op, float(q))
        if m["static_pressure"] + 1e-6 < op.design_pressure:
            continue
        if op.max_sound_level is not None and m["sound_pressure_level_1m"] > op.max_sound_level:
            continue
        if op.min_efficiency is not None and m["efficiency"] < op.min_efficiency:
            continue
        if q > best_q:
            best_q, best_m = float(q), m
    if best_m is None:
        return 0.0, None, False
    return best_q, best_m, True


def violation(metrics: dict, constraints) -> tuple:
    """计算约束违反量。返回 (总违反量, 是否满足全部约束)。"""
    total = 0.0
    satisfied = True
    for c in constraints:
        v = c.violation(metrics.get(c.key, 0.0))
        if v > 0:
            satisfied = False
            total += v
    return total, satisfied


__all__ = ["evaluate", "evaluate_with_metrics", "delivered_capacity", "violation"]