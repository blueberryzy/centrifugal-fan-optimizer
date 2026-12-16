# 离心风扇叶型设计与优化软件

一款基于 **一维气动模型 + 经验声学模型 + 多目标遗传算法** 的离心风扇叶轮
**叶型（叶片型线）设计及优化**工具。可根据工作点（流量/风压/转速）、外型
长宽高尺寸、叶片数、进/出口安装角等条件参数化生成叶型，并以
**"同转速、同噪音预算下风量最大化"**（兼顾效率等目标）进行叶型优化。

- 语言/界面：中文
- 技术栈：Python + Streamlit（Web UI，可选 plotly 交互图）
- 核心算法：纯 NumPy 自实现（无 sklearn/scipy 强依赖），可离线运行
- 优化方法：NSGA-II 多目标遗传算法 + 轻量 RBF 代理模型（机器学习加速）

---

## 功能特性

- **叶型参数化**：支持五种型线——单圆弧、对数螺旋、三次贝塞尔、**C 型（前弯）**、
  **S 型（反曲）**；支持 **3D 展向扭转（twist）**；输出中弧线与吸/压力面坐标。
- **CAD 导出**：生成 3D 叶面网格并导出 **STEP**（AP214 曲面壳 `.stp`）、
  **STL**（封闭三角网格 `.stl`）与 **CSV**（参数 + 点云，Excel 友好），单位 mm。
- **蜗壳/集流器建模**：对数螺旋蜗壳（舌部/扩张角/面积比）与进风口钟形口几何、SVG 草图。
- **两种优化方法**：NSGA-II 多目标遗传算法 + **强化学习（策略梯度 REINFORCE）** 优化器。
- **真实 CFD 接口**：一键生成 **OpenFOAM** 案例（blockMesh + snappyHexMesh + simpleFoam + 边界条件）
  与 **ANSYS CFX** 导入指南，把叶型接入高保真仿真。
- **气动性能**：一维 Euler 方程 + 滑移系数（Wiesner/Stodola）+ 经验损失模型，
  计算全压/静压/轴功率/效率/比转速与 Q-Δp、Q-η、Q-P 特性曲线。
- **噪音预测**：经验声学关联 + 叶片通过频率（BPF）音调修正，输出声功率级
  Lw、1 m 处声压级 Lp(dBA)、比声功率级。
- **多目标优化**：NSGA-II 遗传算法，支持任意目标组合（风量最大化、效率最大化、
  噪音最小化）与约束（最低静压、噪音预算、最低效率）。
- **ML 代理加速**：可选 RBF 径向基代理模型，对已评估样本插值以加速迭代。
- **三种使用形态**：
  1. Streamlit Web 界面（`app.py`）；
  2. 命令行 + 自包含 HTML/SVG 报告（`cli.py`，仅需 numpy）；
  3. Python 库直接调用（`fan.*` 包）。

---

## 快速开始

### 依赖安装

核心（CLI / 库 / 测试）只需 **numpy**：

```bash
pip install numpy
```

完整 Web 界面另需 streamlit（推荐同时装 plotly 以获得交互图）：

```bash
pip install -r requirements.txt
```

> 说明：`scipy / pandas / plotly` 为可选依赖，缺失时会自动降级
> （优化器/代理为纯 numpy 实现，界面图回退为内置 SVG）。

### 1) 命令行（numpy-only，最轻量）

```bash
# 设计模式：给定几何 + 工况，输出性能/噪音并生成报告
python cli.py --mode design --Q 0.02 --P 80 --rpm 3000 \
    --D2 0.12 --D1 0.06 --b 0.025 --Z 11 --beta1 30 --beta2 62 \
    --report examples/fan_report.html

# 优化模式：同转速、噪音≤55dBA、静压≥80Pa 下最大化风量与效率
python cli.py --mode optimize --Q 0.02 --P 80 --rpm 3000 \
    --noise-budget 55 --pop 60 --gen 60 \
    --report examples/fan_opt_report.html

# C 型前弯 + 3D 扭转，并导出 STEP/STL（单位 mm）
python cli.py --mode design --curve c --beta1 35 --beta2 135 --twist 12 \
    --export-step examples/blade_c_twist.stp --export-stl examples/blade_c_twist.stl \
    --report examples/fan_report_c.html
```

`--curve` 可选 `arc / log_spiral / bezier / c / s`；`--twist` 为展向扭转角(°)。
其它导出参数：`--export-csv <file>`、`--export-openfoam <dir>`。
用浏览器打开生成的 HTML 即可查看叶型、性能曲线、Pareto 前沿与最优方案。

### 2) Streamlit Web 界面

```bash
streamlit run app.py
```

打开后在左侧边栏输入几何/工况/优化参数，主区五个标签页：
**叶型设计 → 工况与性能 → 优化 → 结果对比 → 说明**。

### 3) Python 库调用

```python
from fan.core import FanSpec, OperatingPoint, ProblemSpec, DEFAULT_VARIABLES, DEFAULT_OBJECTIVES, DEFAULT_CONSTRAINTS
from fan import performance, optimization

fan = FanSpec(outer_diameter=0.12, inner_diameter=0.06, blade_width=0.025,
              blade_count=11, inlet_angle=30.0, outlet_angle=62.0)
op = OperatingPoint(design_flow=0.02, design_pressure=80.0,
                    rotational_speed=3000.0, max_sound_level=55.0)

perf = performance.evaluate(fan, op)                 # 单点评估
q_star, metrics, ok = performance.delivered_capacity(fan, op)  # 同约束下最大可送达风量

problem = ProblemSpec(DEFAULT_VARIABLES, DEFAULT_OBJECTIVES, DEFAULT_CONSTRAINTS)
result = optimization.run_optimization(fan, op, problem, pop_size=60, generations=60)
print(result.front_objectives())                     # Pareto 前沿 (目标数 × 解数)
```

---

## 项目结构

```
centrifugal-fan-optimizer/
├── app.py                    # Streamlit Web 界面入口
├── cli.py                    # 命令行 + HTML/SVG 报告
├── requirements.txt
├── fan/                      # 核心包（纯 numpy）
│   ├── core.py               # 统一数据契约（FanSpec/OperatingPoint/…/优化变量）
│   ├── geometry.py           # 叶型参数化（5 种型线 + 3D 扭转）
│   ├── aerodynamics.py       # 一维气动性能模型
│   ├── acoustics.py          # 经验声学噪音模型
│   ├── performance.py        # 统一评估入口 + delivered_capacity
│   ├── optimization.py       # NSGA-II + RBF 代理
│   ├── step_export.py        # STEP / STL 导出（无 CAD 内核）
│   └── viz.py                # 纯 SVG 可视化
├── ui/views.py               # Streamlit 业务逻辑层（纯函数，可独立测试）
├── docs/                     # 纯前端离线网页版（index.html + fan-core.js）
├── tests/                    # 单元 + 集成测试
└── examples/                 # 生成的示例报告与 CAD 文件（HTML/STP/STL）
```

---

## 物理模型（简要）

| 模块 | 关键公式/方法 |
|---|---|
| 气动 | 理论全压升 Δp_t,th = ρ·(u₂·c_u₂ − u₁·c_u₁)（Euler 方程）；滑移系数 σ（Wiesner `1−√sinβ₂/Z^0.7`，异常回退 Stodola）；水力效率 η = η_max·exp(−((φ−φ_d)/w)²)·f_Z·η_inc |
| 声学 | Lw = Ks + 10·lg(Q) + 20·lg(Δp_t) + 20·lg(u₂/u₂_ref) + BPF 音调项；Lp(1m) = Lw − 10·lg(2πr²) + A计权修正；BPF = Z·n/60 |
| 几何 | 中弧线 r∈[D1/2, D2/2]；β 相对圆周切线方向；吸/压面 = 中弧线 ± t/2·法向；C 型 β₂>90° 前弯，S 型 β 跨 90° 反曲；3D 为 β(s)=β+twist·s 展向线性扭转 |

> ⚠️ **重要**：气动与噪音为**一维/经验模型**，用于方案初选与趋势比较，
> **不能替代 CFD 或实验**。默认系数针对小型离心风机做了量级标定。

---

## 优化方法说明

- **目标语义**：对每组几何，在同转速下扫描流量，求满足
  「静压 ≥ 设计静压、噪音 ≤ 预算、效率 ≥ 下限」的**最大可送达风量 Q\***，
  以 Q* 作为"风量最大化"目标——即"同转速、同噪音下风量最大"的良定义形式。
- **NSGA-II**：快速非支配排序 + 拥挤距离 + 二元锦标赛（可行性优先）+
  SBX 交叉 + 多项式变异，精英保留；支持整数变量（叶片数）与约束。
- **RBF 代理**：高斯核 `φ(r)=exp(−(r/h)²)` 插值，训练后按概率替代真实评估，
  用于加速；可关闭（`use_surrogate=False`）。
- 输出 **Pareto 前沿**（风量↔效率折中），供工程师在"最大风量"与"最高效率"之间取舍。

---

## 测试

```bash
set PYTHONPATH=.            # Windows：$env:PYTHONPATH="."
python tests/test_core.py          # 数据契约单元测试（7 项）
python tests/test_integration.py   # 端到端集成测试（4 项）
python tests/test_geometry_3d.py   # C/S 叶型 + 3D + STEP/STL 导出（5 项）
```

---

## 免责声明

本软件提供工程初选参考，作者不对依据其结果做出的设计决策承担责任。
高保真叶型设计请结合 CFD（如 OpenFOAM/CFX/Fluent）与实验验证。
