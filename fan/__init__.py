"""离心风扇叶型设计及优化包。

模块划分：
- fan.core        统一数据契约（几何参数、工况、性能结果、优化变量）
- fan.geometry    叶型参数化与坐标生成
- fan.aerodynamics 一维气动性能模型
- fan.acoustics   经验声学噪音模型
- fan.performance 统一评估入口（几何+工况 -> 性能+噪音）
- fan.optimization 遗传算法(NSGA-II) 与 ML 代理模型
"""
from .core import (
    FanSpec,
    OperatingPoint,
    PerformanceResult,
    BladeCurve,
    Blade3D,
    VariableSpec,
    Objective,
    Constraint,
    ProblemSpec,
    DEFAULT_VARIABLES,
    DEFAULT_OBJECTIVES,
    DEFAULT_CONSTRAINTS,
    CURVE_ARC,
    CURVE_LOG_SPIRAL,
    CURVE_BEZIER,
    CURVE_C,
    CURVE_S,
    CURVE_TYPES,
    APP_VERSION,
)

__all__ = [
    "FanSpec",
    "OperatingPoint",
    "PerformanceResult",
    "BladeCurve",
    "Blade3D",
    "VariableSpec",
    "Objective",
    "Constraint",
    "ProblemSpec",
    "DEFAULT_VARIABLES",
    "DEFAULT_OBJECTIVES",
    "DEFAULT_CONSTRAINTS",
    "CURVE_ARC",
    "CURVE_LOG_SPIRAL",
    "CURVE_BEZIER",
    "CURVE_C",
    "CURVE_S",
    "CURVE_TYPES",
    "APP_VERSION",
]

__version__ = APP_VERSION
