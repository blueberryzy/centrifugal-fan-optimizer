"""离心风扇经验声学（噪音）预测模型。

采用风机噪声经验关联（Madison–Graham 型"比声功率级"公式）+ 叶片通过频率
(BPF) 音调修正，输出声功率级、1m 处声压级（A 计权近似）以及宽带/音调分项，
供优化目标与约束直接消费。

——————————————————————————————————————————————————
模型总览
——————————————————————————————————————————————————
1) 叶片通过频率
       BPF = Z * n / 60  （直接复用 core.blade_pass_frequency）

2) 比声功率级基准（含叶尖周速修正，可直接并入 Ks）
       u2 = tip_speed(fan, op) = n * π * D2 / 60          [m/s]
       tip_corr = 20*log10(u2 / u2_ref),  u2_ref = 40 m/s
       Ks_eff   = Ks_base + tip_corr,       Ks_base = 40 dB

3) 宽带噪声分量（连续背景谱）
       broadband_dB = Ks_eff + 10*log10(Q) + 20*log10(Δp_t)
       Q [m^3/s]，Δp_t [Pa]。等价于 Lw = Ks + 10*log10(Q/Q0) + 20*log10(Δp_t/Δp0)
       且取 Q0 = 1 m^3/s、Δp0 = 1 Pa。

4) 音调分量（BPF 离散音）
       ratio = TONAL_REF * (Z_REF/Z)^TONAL_Z_EXP * (GAP_REF/cut_off_gap)^TONAL_GAP_EXP
       tonal_dB = broadband_dB + 10*log10(ratio)
       —— ratio 为音调能量相对宽带背景的比值；叶片数 Z 增大或舌部间隙
          cut_off_gap 增大时 ratio 下降（弱化 BPF 尖峰）。

5) 总声功率级：宽带 + 音调按能量叠加
       Lw = 10*log10(10^(broadband/10) + 10^(tonal/10))
          = broadband_dB + 10*log10(1 + ratio)          [dB, re 1e-12 W]

6) 1m 处声压级：自由场半球辐射 + A 计权近似
       Lp(1m) = Lw - 10*log10(2*π*r^2) + A_w(BPF),  r = 1 m
              ≈ Lw - 7.98 + A_w(BPF)                        [dBA]
       A_w 在 500~4000 Hz 敏感区为 0~+4 dB，其余频段略减（对数频率插值）。

7) 比声功率级（供对照，回算）
       Ks = Lw - 10*log10(Q) - 20*log10(Δp_t)

数值健壮性：Q、Δp_t、cut_off_gap 非正时用小的正值下限保护，结果无 NaN。
——————————————————————————————————————————————————
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

from .core import (
    FanSpec,
    OperatingPoint,
    PerformanceResult,
    blade_pass_frequency,
    tip_speed,
)

# ---------------------------------------------------------------------------
# 经验常数（可调）
# ---------------------------------------------------------------------------
KS_BASE = 40.0          # 比声功率级基准 Ks0 [dB]（离心风机典型 35~45 dB）
U2_REF = 40.0           # 叶尖周速参考值 [m/s]

# —— 宽带/音调拆分 ——
# ratio = TONAL_REF * (Z_REF/Z)^TONAL_Z_EXP * (GAP_REF/cut_off_gap)^TONAL_GAP_EXP
TONAL_REF = 2.0         # 参考点（Z=Z_REF, gap=GAP_REF）音调/宽带能量比
Z_REF = 7.0             # 参考叶片数 [-]
TONAL_Z_EXP = 1.5       # 叶片数衰减指数（Z 增大 -> 音调略降）
GAP_REF = 0.004         # 参考舌部间隙 [m]
TONAL_GAP_EXP = 0.8     # 舌部间隙衰减指数（gap 增大 -> 音调略降）

# —— A 计权近似（随 BPF 频率的敏感性修正，对数频率线性插值）——
#        500~4000 Hz 敏感区 0~+4 dB，其余频段略减
_A_FREQS = np.array([31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0])
_A_DB = np.array([-9.0, -7.0, -5.0, -2.5, 0.0, 2.0, 4.0, 1.0, -3.0, -7.0])

# —— 数值下限保护 ——
_Q_MIN = 1e-6           # 流量下限 [m^3/s]
_DP_MIN = 1e-3          # 全压下限 [Pa]
_GAP_MIN = 1e-4         # 舌部间隙下限 [m]
_BPF_MIN = 1.0          # A 计权查表用 BPF 下限 [Hz]
_RATIO_MIN = 1e-6       # 音调能量比下限（避免 log10(0)）


def _a_weight_correction(f_hz: float) -> float:
    """BPF 频率处的 A 计权近似修正 [dB]。"""
    f = max(float(f_hz), _BPF_MIN)
    return float(np.interp(math.log10(f), np.log10(_A_FREQS), _A_DB))


def _energy_sum(*levels_db: float) -> float:
    """能量叠加：10*log10(Σ 10^(Li/10))，等价于分贝相加。"""
    return 10.0 * math.log10(sum(10.0 ** (x / 10.0) for x in levels_db))


def predict(fan: FanSpec, op: OperatingPoint, perf: PerformanceResult) -> Dict[str, float]:
    """预测离心风扇经验声学指标。

    参数
    ----
    fan : FanSpec         叶轮几何（叶片数、外径、舌部间隙等）
    op  : OperatingPoint  运行工况（转速）
    perf: PerformanceResult 气动结果（流量、全压）

    返回
    ----
    dict，至少含 sound_power_level / sound_pressure_level_1m / bpf_hz /
    tonal_dB / broadband_dB / specific_sound_level，另附若干调试分项。
    """
    # —— 输入提取与下限保护（保证 log10 无 NaN）——
    q = max(float(perf.flow_rate), _Q_MIN)
    dp_t = max(float(perf.total_pressure), _DP_MIN)
    z = max(float(fan.blade_count), 1.0)
    gap = max(float(fan.cut_off_gap), _GAP_MIN)

    bpf = float(blade_pass_frequency(fan, op))
    u2 = max(float(tip_speed(fan, op)), 1e-6)

    # —— 1. 比声功率级基准 + 叶尖周速修正 ——
    ks_base = KS_BASE
    tip_corr = 20.0 * math.log10(u2 / U2_REF)          # 转速/尺寸对噪声的主导影响
    ks_eff = ks_base + tip_corr                        # 并入 Ks 的有效比声功率级

    # —— 2. 宽带噪声分量 ——
    broadband_dB = ks_eff + 10.0 * math.log10(q) + 20.0 * math.log10(dp_t)

    # —— 3. 音调分量（BPF 离散音）——
    ratio = TONAL_REF * (Z_REF / z) ** TONAL_Z_EXP * (GAP_REF / gap) ** TONAL_GAP_EXP
    ratio = max(ratio, _RATIO_MIN)
    tonal_dB = broadband_dB + 10.0 * math.log10(ratio)

    # —— 4. 总声功率级：宽带 + 音调能量叠加 ——
    lw = _energy_sum(broadband_dB, tonal_dB)
    tonal_inc = 10.0 * math.log10(1.0 + ratio)         # 与 10*log10(1+ratio) 等价

    # —— 5. 1m 处声压级：自由场半球辐射 + A 计权近似 ——
    r = 1.0
    lw_to_lp = -10.0 * math.log10(2.0 * math.pi * r * r)  # ≈ -7.98 dB
    a_corr = _a_weight_correction(bpf)
    lp_1m = lw + lw_to_lp + a_corr

    # —— 6. 比声功率级（供对照，回算） ——
    ks = lw - 10.0 * math.log10(q) - 20.0 * math.log10(dp_t)

    return {
        # —— 核心指标 ——
        "sound_power_level": float(lw),                # 总声功率级 Lw [dB, re 1e-12 W]
        "sound_pressure_level_1m": float(lp_1m),       # 1m 声压级 [dBA]
        "bpf_hz": float(bpf),                          # 叶片通过频率 [Hz]
        "tonal_dB": float(tonal_dB),                   # 离散音分量 [dB]
        "broadband_dB": float(broadband_dB),           # 宽带分量 [dB]
        "specific_sound_level": float(ks),             # 比声功率级 Ks [dB]
        # —— 调试分项 ——
        "tip_speed": float(u2),                        # 叶尖周速 [m/s]
        "ks_base": float(ks_base),                     # Ks 基准 [dB]
        "tip_speed_correction_dB": float(tip_corr),    # 叶尖周速修正 [dB]
        "tonal_increment_dB": float(tonal_inc),        # 音调增量 10*log10(1+ratio) [dB]
        "a_weight_correction_dB": float(a_corr),       # A 计权修正 [dB]
    }


__all__ = ["predict", "KS_BASE", "U2_REF"]