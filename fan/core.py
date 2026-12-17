"""统一数据契约与基础工具（所有模块共享的"合同"）。

物理单位约定（全部 SI）：
- 长度：米 (m)
- 角度：度 (deg)（仅在 FanSpec 中保存角度；内部计算统一转为弧度）
- 转速：转/分 (rpm)
- 流量：立方米/秒 (m^3/s)
- 压力：帕 (Pa)
- 功率：瓦 (W)
- 声功率级/声压级：分贝 (dB, re 1e-12 W / 20e-6 Pa)

模块间数据流：
    FanSpec(几何) ─┐
                   ├─> fan.performance.evaluate() ─> PerformanceResult(性能+噪音)
    OperatingPoint ─┘

其它模块约定：
- fan.geometry.build_blade(fan, n_points) -> BladeCurve   （生成叶型型线坐标）
- fan.aerodynamics.perf_curve(fan, op, flows) -> (pressures, powers, efficiencies)
- fan.acoustics.predict(fan, op, perf) -> 声学指标(写入 PerformanceResult 或返回 dict)
- fan.optimization.Optimizer.run(fan0, op, problem) -> 优化结果
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 常数
# ---------------------------------------------------------------------------
RHO_AIR = 1.2                 # 空气密度 kg/m^3
MU_AIR = 1.81e-5              # 空气动力粘度 Pa·s
C_SOUND = 343.0               # 声速 m/s（标准工况）
P0_REF = 1.0e-12              # 声功率参考 1e-12 W
G = 9.80665

DEG = math.pi / 180.0


def deg2rad(x: float) -> float:
    return x * DEG


def rad2deg(x: float) -> float:
    return x / DEG


# ---------------------------------------------------------------------------
# 叶型型线类型
# ---------------------------------------------------------------------------
CURVE_ARC = "arc"                  # 单圆弧（经典做法）
CURVE_LOG_SPIRAL = "log_spiral"    # 对数螺旋线（等角叶片）
CURVE_BEZIER = "bezier"            # 三次贝塞尔（更灵活，含中间控制点）
CURVE_C = "c"                      # C 型（前弯叶片，beta2 > 90°，叶片尖端指向旋转方向）
CURVE_S = "s"                      # S 型（反曲叶片，双曲率，进口/出口弯向相反）

CURVE_TYPES = (CURVE_ARC, CURVE_LOG_SPIRAL, CURVE_BEZIER, CURVE_C, CURVE_S)


# ---------------------------------------------------------------------------
# 几何参数
# ---------------------------------------------------------------------------
@dataclass
class FanSpec:
    """离心叶轮几何参数（既是设计输入，也是优化变量容器）。

    变量边界见 DEFAULT_VARIABLES，物理含义见各字段注释。
    """
    # —— 叶轮外廓 ——
    outer_diameter: float = 0.120        # 叶轮外径 D2 [m]
    inner_diameter: float = 0.060        # 叶轮内径 D1 [m]
    blade_width: float = 0.025           # 叶轮出口叶宽 b [m]
    # —— 叶片 ——
    blade_count: int = 11                # 叶片数 Z [-]
    inlet_angle: float = 30.0            # 进口安装角 beta1 [deg]（相对切线方向）
    outlet_angle: float = 62.0           # 出口安装角 beta2 [deg]（相对切线方向）
    blade_thickness: float = 0.0012      # 叶片厚度 t [m]
    curve_type: str = CURVE_ARC          # 叶型型线：arc / log_spiral / bezier / c(前弯) / s(反曲)
    twist_angle: float = 0.0             # 3D 展向扭转角 [deg]：beta1/beta2 从轮毂(s=0)到前盘(s=1)线性变化量
    # —— 蜗壳 ——
    volute_width: float = 0.032          # 蜗壳宽度 [m]
    cut_off_gap: float = 0.006           # 蜗壳舌部间隙 delta [m]

    def validate(self) -> List[str]:
        """返回几何合法性错误列表（空列表表示合法）。"""
        errs: List[str] = []
        if self.outer_diameter <= self.inner_diameter:
            errs.append(f"外径({self.outer_diameter})必须大于内径({self.inner_diameter})")
        if self.inner_diameter <= 0 or self.outer_diameter <= 0:
            errs.append("内、外径必须为正")
        if self.blade_width <= 0:
            errs.append("叶宽必须为正")
        if self.blade_count < 3:
            errs.append("叶片数至少为 3")
        if not (0 < self.inlet_angle < 90) or not (0 < self.outlet_angle < 170):
            errs.append("叶片安装角必须在合理范围 (进口 0~90°, 出口 0~170°；前弯叶片出口角>90°)")
        if self.blade_thickness <= 0:
            errs.append("叶片厚度必须为正")
        if self.curve_type not in CURVE_TYPES:
            errs.append(f"未知叶型类型 {self.curve_type}，可选 {CURVE_TYPES}")
        return errs

    def to_vector(self, variables: Sequence["VariableSpec"]) -> np.ndarray:
        """按 variables 顺序提取优化变量为浮点向量（categorical 取选项下标）。"""
        arr = []
        for v in variables:
            val = getattr(self, v.name)
            if v.vtype == "categorical" and v.options:
                arr.append(float(v.options.index(val)) if val in v.options else float(v.low))
            else:
                arr.append(float(val))
        return np.array(arr)

    def from_vector(self, x: Sequence[float], variables: Sequence["VariableSpec"]) -> "FanSpec":
        """用向量 x 覆盖 FanSpec 中的对应变量字段（保持其余字段不变）。"""
        d = {}
        for i, v in enumerate(variables):
            if v.vtype == "categorical" and v.options:
                idx = int(round(x[i])) - int(round(v.low))
                idx = max(0, min(len(v.options) - 1, idx))
                d[v.name] = v.options[idx]
            elif v.vtype == "int":
                d[v.name] = int(round(x[i]))
            else:
                d[v.name] = x[i]
        return replace(self, **d)


# ---------------------------------------------------------------------------
# 工况
# ---------------------------------------------------------------------------
@dataclass
class OperatingPoint:
    """运行工况与约束点。"""
    design_flow: float = 0.020           # 设计流量 Q [m^3/s]
    design_pressure: float = 80.0        # 设计静压 Δp [Pa]（需达到的最低静压）
    rotational_speed: float = 3000.0     # 转速 n [rpm]
    rho: float = RHO_AIR                 # 流体密度 [kg/m^3]
    mu: float = MU_AIR                   # 动力粘度 [Pa·s]
    # —— 约束预算 ——
    max_sound_level: Optional[float] = 65.0   # 允许最大声压级(1m) [dBA]，None 表示不约束
    min_efficiency: Optional[float] = None    # 允许最低全压效率，None 表示不约束

    @property
    def rad_s(self) -> float:
        """角速度 rad/s。"""
        return self.rotational_speed * 2.0 * math.pi / 60.0


# ---------------------------------------------------------------------------
# 性能结果
# ---------------------------------------------------------------------------
@dataclass
class PerformanceResult:
    """一次评估的性能 + 声学输出。"""
    flow_rate: float = 0.0               # 实际流量 Q [m^3/s]
    total_pressure: float = 0.0          # 全压 Δp_t [Pa]
    static_pressure: float = 0.0         # 静压 Δp_s [Pa]
    shaft_power: float = 0.0             # 轴功率 P [W]
    hydraulic_power: float = 0.0         # 有效功率 P_eff [W]
    efficiency: float = 0.0              # 全压效率 η [-]
    specific_speed: float = 0.0          # 比转速 ns [-]
    # —— 声学 ——
    sound_power_level: float = 0.0       # 声功率级 Lw [dB]
    sound_pressure_level_1m: float = 0.0 # 1m 处声压级 Lp [dBA]（核心噪音指标）
    bpf_hz: float = 0.0                  # 叶片通过频率 BPF [Hz]
    # 用于调试/展示的分项
    detail: Dict[str, float] = field(default_factory=dict)

    def as_metrics(self) -> Dict[str, float]:
        """转为指标字典，供 UI 与优化器使用。"""
        return {
            "flow_rate": float(self.flow_rate),
            "total_pressure": float(self.total_pressure),
            "static_pressure": float(self.static_pressure),
            "shaft_power": float(self.shaft_power),
            "efficiency": float(self.efficiency),
            "specific_speed": float(self.specific_speed),
            "sound_power_level": float(self.sound_power_level),
            "sound_pressure_level_1m": float(self.sound_pressure_level_1m),
            "bpf_hz": float(self.bpf_hz),
        }


# ---------------------------------------------------------------------------
# 叶型坐标输出
# ---------------------------------------------------------------------------
@dataclass
class BladeCurve:
    """单个叶片中弧线（或闭合叶型）的离散坐标。

    Points 约定：numpy 数组，形状 (N, 2)，列 0 为 x，列 1 为 y，原点在叶轮中心。
    默认位于 r ∈ [D1/2, D2/2] 的半径区间，按半径从内到外排列。
    可选携带叶型吸力面/压力面(suction/pressure)用于闭合展示。
    """
    points: np.ndarray                   # 中弧线 (N,2)
    suction: Optional[np.ndarray] = None # 吸力面 (N,2)（可选）
    pressure: Optional[np.ndarray] = None# 压力面 (N,2)（可选）
    radius: Optional[np.ndarray] = None  # 与 points 对应的极径 [m]

    def __post_init__(self):
        if self.points is not None:
            self.points = np.asarray(self.points, dtype=float)
            if self.radius is None:
                self.radius = np.hypot(self.points[:, 0], self.points[:, 1])


# ---------------------------------------------------------------------------
# 3D 叶型坐标输出（供 STEP/STL 导出与三维显示）
# ---------------------------------------------------------------------------
@dataclass
class Blade3D:
    """3D 叶片的展向截面网格（忽略叶片厚度方向的实体化，仅给出曲面网格）。

    约定：
    - spans   : (M,) 展向归一化坐标 s ∈ [0,1]；0 = 轮毂/后盘侧，1 = 前盘/集流器侧。
    - camber  : (M, N, 3) 中弧面点 (x, y, z)，z 沿叶轮轴向（叶宽方向），z = s * blade_width。
    - pressure: (M, N, 3) 压力面点（中弧面沿法向外偏 +t/2）。
    - suction : (M, N, 3) 吸力面点（中弧面沿法向外偏 −t/2）。
    每层截面 s_i 由 2D 叶型（curve_type，含 C/S）在 z_i 平面内按 β(s_i) 生成，
    其中 β(s) = β + twist_angle * s（展向线性扭转）。
    """
    spans: np.ndarray
    camber: np.ndarray
    pressure: np.ndarray
    suction: np.ndarray

    def __post_init__(self):
        self.spans = np.asarray(self.spans, dtype=float)
        self.camber = np.asarray(self.camber, dtype=float)
        self.pressure = np.asarray(self.pressure, dtype=float)
        self.suction = np.asarray(self.suction, dtype=float)


# ---------------------------------------------------------------------------
# 优化定义
# ---------------------------------------------------------------------------
@dataclass
class VariableSpec:
    """一个优化变量：名称与上下界。"""
    name: str
    low: float
    high: float
    vtype: str = "float"          # "float" | "int" | "categorical"
    unit: str = ""
    options: Optional[List] = None  # categorical 时的可选值列表

    def __repr__(self) -> str:
        return f"<Var {self.name} [{self.low},{self.high}] {self.unit}>"


@dataclass
class Objective:
    """优化目标：引用 PerformanceResult/metrics 中的一个键，maximize 或 minimize。"""
    key: str
    maximize: bool = True         # False 表示最小化
    label: str = ""

    def sens(self, value: float) -> float:
        """转成统一"越大越好"的适应度方向。"""
        return float(value) if self.maximize else -float(value)


@dataclass
class Constraint:
    """优化约束：metrics[key] 与 threshold 的比较。"""
    key: str
    threshold: float
    op: str = ">="                # ">=" | "<=" | "=="
    label: str = ""

    def violation(self, value: float) -> float:
        """返回违反量（>0 表示违反，<=0 表示满足），带归一化。"""
        v = float(value)
        ref = max(abs(self.threshold), 1e-9)
        if self.op == ">=":
            return (self.threshold - v) / ref
        if self.op == "<=":
            return (v - self.threshold) / ref
        if self.op == "==":
            return abs(v - self.threshold) / ref
        return 0.0


@dataclass
class ProblemSpec:
    """一个完整优化问题的描述。"""
    variables: List[VariableSpec] = field(default_factory=list)
    objectives: List[Objective] = field(default_factory=list)
    constraints: List[Constraint] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 默认优化问题：同转速、同噪音预算下最大化风量/效率
# ---------------------------------------------------------------------------
# 寻优变量 = 外形尺寸(D2/D1/叶宽/叶厚/叶片数) + 叶型型线(进出口角/3D扭转/叶型类型)。
# 各变量边界可在 UI 里覆盖；叶型类型为离散 5 选 1。
DEFAULT_VARIABLES = [
    VariableSpec("outer_diameter", 0.05, 0.40, "float", "m"),
    VariableSpec("inner_diameter", 0.02, 0.30, "float", "m"),
    VariableSpec("blade_width", 0.01, 0.10, "float", "m"),
    VariableSpec("blade_thickness", 0.0005, 0.005, "float", "m"),
    VariableSpec("blade_count", 5, 30, "int", "片"),
    VariableSpec("inlet_angle", 10.0, 70.0, "float", "°"),
    VariableSpec("outlet_angle", 40.0, 160.0, "float", "°"),
    VariableSpec("twist_angle", -20.0, 20.0, "float", "°"),
    VariableSpec("curve_type", 0, 4, "categorical", "", options=list(CURVE_TYPES)),
]

DEFAULT_OBJECTIVES = [
    Objective("flow_rate", maximize=True, label="风量最大化"),
    Objective("efficiency", maximize=True, label="效率最大化"),
    # 说明：噪音按"同转速同噪音"作为约束处理（见 DEFAULT_CONSTRAINTS）；
    # 如需把噪音也作为最小化目标，可在此追加：
    # Objective("sound_pressure_level_1m", maximize=False, label="噪音最小化"),
]

DEFAULT_CONSTRAINTS = [
    Constraint("static_pressure", 0.0, ">=", "静压≥设计值(运行时动态设阈值)"),
    Constraint("sound_pressure_level_1m", 1e9, "<=", "噪音≤预算(运行时动态设阈值)"),
]


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def impeller_sketch(fan: FanSpec, n_blades: int = 1, n_points: int = 120) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回叶轮内外圆轮廓点（供绘图）：(inner_ring, outer_ring, volute_hint)。"""
    th = np.linspace(0, 2 * math.pi, 360)
    inner = np.c_[fan.inner_diameter / 2 * np.cos(th),
                  fan.inner_diameter / 2 * np.sin(th)]
    outer = np.c_[fan.outer_diameter / 2 * np.cos(th),
                  fan.outer_diameter / 2 * np.sin(th)]
    vol = np.c_[(fan.outer_diameter / 2 + fan.cut_off_gap) * np.cos(th),
                (fan.outer_diameter / 2 + fan.cut_off_gap) * np.sin(th)]
    return inner, outer, vol


def tip_speed(fan: FanSpec, op: OperatingPoint) -> float:
    """叶尖周速 u2 [m/s]。"""
    return op.rotational_speed * math.pi * fan.outer_diameter / 60.0


def blade_pass_frequency(fan: FanSpec, op: OperatingPoint) -> float:
    """叶片通过频率 BPF [Hz]。"""
    return fan.blade_count * op.rotational_speed / 60.0


__all__ = [
    "RHO_AIR", "MU_AIR", "C_SOUND", "P0_REF", "G", "DEG",
    "deg2rad", "rad2deg",
    "CURVE_ARC", "CURVE_LOG_SPIRAL", "CURVE_BEZIER", "CURVE_C", "CURVE_S", "CURVE_TYPES",
    "FanSpec", "OperatingPoint", "PerformanceResult", "BladeCurve", "Blade3D",
    "VariableSpec", "Objective", "Constraint", "ProblemSpec",
    "DEFAULT_VARIABLES", "DEFAULT_OBJECTIVES", "DEFAULT_CONSTRAINTS",
    "impeller_sketch", "tip_speed", "blade_pass_frequency",
]