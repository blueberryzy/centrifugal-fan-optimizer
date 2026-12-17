# 离心风扇叶型设计与优化 —— 物理模型与优化算法说明

> 版本：`v1.11.0` · 最后更新：2026-12-17
> 适用代码：`fan/core.py`、`fan/aerodynamics.py`、`fan/acoustics.py`、`fan/geometry.py`、`fan/performance.py`、`fan/optimization.py`（Python 版），以及 `docs/fan-core.js`（纯前端逐公式对齐的 JS 移植版）。

---

## 目录

1. [总体架构](#1-总体架构)
2. [物理建模](#2-物理建模)
   - 2.1 一维气动模型
   - 2.2 经验声学模型
   - 2.3 几何建模（叶型 / 3D 扭转 / 蜗壳）
   - 2.4 单位与符号约定
3. [性能评估与"可送达风量"](#3-性能评估与可送达风量)
4. [优化算法](#4-优化算法)
   - 4.1 NSGA-II 多目标遗传算法
   - 4.2 REINFORCE 策略梯度强化学习
   - 4.3 RBF 代理模型加速
   - 4.4 优化变量与编码
   - 4.5 两种寻优模式
5. [模型标定与已知局限](#5-模型标定与已知局限)
6. [文件索引](#6-文件索引)

---

## 1. 总体架构

软件以**一维稳态（1D steady）**模型对离心风扇叶轮做快速性能评估，并用**多目标进化/强化学习**对叶型型线寻优。数据流：

```
FanSpec(几何)   ─┐
                 ├─> fan.performance.evaluate() ─> PerformanceResult(气动+声学)
OperatingPoint(工况) ─┘
```

- `FanSpec`：叶轮几何（外径/内径/叶宽/叶厚/叶片数/进出口角/叶型类型/扭转角/舌部间隙等）。
- `OperatingPoint`：工况（设计流量、设计静压、转速、空气密度、噪音预算、最低效率）。
- `PerformanceResult`：全压、静压、轴功率、效率、比转速、声功率级、1m 声压级、BPF。

所有计算**仅依赖 numpy + 标准库**；单位统一为 SI（见 2.4）。Streamlit / 网页 / 命令行三个入口共用同一套核心。

---

## 2. 物理建模

### 2.1 一维气动模型（`fan/aerodynamics.py`）

采用**透平机械欧拉方程（Euler）** + **滑移系数** + **经验损失**，适合设计初期快速评估。

#### 速度三角形

| 量 | 公式 | 说明 |
|---|---|---|
| 叶尖周速 | \(u_2 = \pi D_2 n / 60\) | \(n\) 为转速 [rpm] |
| 子午速度 | \(c_{m2} = Q / (\pi D_2 b)\) | 出口轴向/子午速度 |
| 理论出口切向速度 | \(c_{u2,\infty} = u_2 - c_{m2}/\tan\beta_2\) | 无滑移假设 |
| 实际切向速度 | \(c_{u2} = \sigma \cdot c_{u2,\infty}\) | 滑移修正 |
| 出口绝对速度 | \(c_{out} = \sqrt{c_{m2}^2 + c_{u2}^2}\) | 含切向分量 |

#### 滑移系数 σ

优先 **Wiesner** 公式，异常（叶片数过少）时回退 **Stodola**：

\[
\sigma = 1 - \frac{\sqrt{\sin\beta_2}}{Z^{0.7}} \quad\text{(Wiesner)};\qquad
\sigma = 1 - \frac{\pi \sin\beta_2}{Z} \quad\text{(Stodola 回退)}
\]

σ 限制在 [0.3, 0.95]。

#### 理论全压

\[
\Delta p_{t,th} = \rho\,(u_2 c_{u2} - u_1 c_{u1}),\qquad c_{u1}=0\ \text{(入口无预旋)}
\]

#### 实际全压（含水力效率）

\[
\eta_{hyd} = \eta_{max}\cdot f_Z,\qquad
\Delta p_t = \Delta p_{t,th} \cdot \eta_{hyd}
\]

- 峰值水力效率 \(\eta_{max}\)：出口角 \(\beta_2\in[40^\circ,90^\circ]\) 线性映射到 [0.72, 0.60]（后弯适中角度最高，接近径向/前弯略降）。
- 叶片数修正 \(f_Z = \min(1.0, 0.82+0.18\,Z/12)\)，下限 0.80（Z≥12 时饱和为 1.0）。

#### 静压（含蜗壳扩压恢复）

\[
\Delta p_s = \Delta p_t - (1-\eta_{vol})\cdot \tfrac12 \rho c_{out}^2,\qquad \eta_{vol}=0.60
\]

- \(\eta_{vol}\) 为**蜗壳/扩散器把出口动压恢复为静压的比例**（典型 0.5~0.7）。这是多叶片/前弯鼓风机（如笔记本离心风扇）的关键项：若不恢复，静压会被系统性低估。
- 前弯叶片（\(\beta_2>90^\circ\)）在 \(Q>Q_d\) 时另加回流/失速损失 \(0.25\,\rho u_2^2\,(Q/Q_d-1)^2\)，使静压峰值更接近设计点。

#### 效率与功率

\[
\eta = \eta_{max}\,f_Z \cdot \frac{Q}{Q_d} \exp\!\left(1-\frac{Q}{Q_d}\right)
\qquad\text{(设计流量处达峰，Q→0 与自由输送时趋 0)}
\]

\[
P_{hyd} = \Delta p_t\, Q,\qquad
P_{shaft} = \frac{P_{hyd}}{\eta} + P_{shutoff}
\]

\[
P_{shutoff} = 0.35\,(\Delta p_{t,th}\, Q_d)\cdot \max(1-Q/Q_d,\ 0)
\qquad\text{(关阀回流功耗 ≈ 35% 设计轴功率)}
\]

#### 无量纲比转速

\[
\Omega_s = \frac{\omega\sqrt{Q}}{(\Delta p_t/\rho)^{0.75}},\qquad \omega = 2\pi n/60\ \text{[rad/s]}
\]

离心风机典型 \(\Omega_s \in [0.4, 1.2]\)。

---

### 2.2 经验声学模型（`fan/acoustics.py`）

基于风机定律（fan law）的经验模型，输出**声功率级 Lw**、**1m 声压级 Lp(1m)**、**叶片通过频率 BPF**。

\[
\text{BPF} = Z\, n / 60\ \text{[Hz]}
\]

**声功率级 Lw（宽带 + 音调叠加）**：

\[
K_s = K_{s0} + 20\log_{10}\!\left(\frac{u_2}{u_{2,ref}}\right)
\qquad(K_{s0}=40\ \text{dB},\ u_{2,ref}=40\ \text{m/s})
\]

\[
L_{w,bb} = K_s + 10\log_{10} Q + 20\log_{10} \Delta p_t
\qquad\text{(宽带)}
\]

\[
r = 2.0\cdot\left(\frac{7}{Z}\right)^{1.5}\left(\frac{0.004}{\delta}\right)^{0.8},\qquad
L_{w,tonal} = L_{w,bb} + 10\log_{10} r
\qquad\text{(BPF 离散音)}
\]

\[
L_w = 10\log_{10}\!\left(10^{L_{w,bb}/10} + 10^{L_{w,tonal}/10}\right)
\qquad\text{(能量叠加)}
\]

**1m 声压级（自由场半球 + A 计权）**：

\[
L_p(1\text{m}) = L_w - 10\log_{10}(2\pi) + A_w(\text{BPF})
\ \approx\ L_w - 7.98 + A_w(\text{BPF})
\]

- A 计权 \(A_w\) 采用 **IEC 61672** 标准值（31.5 Hz: −39.4 … 1 kHz: 0.0 … 4 kHz: +1.0），对数频率线性插值。

---

### 2.3 几何建模（`fan/geometry.py`）

#### 中弧线（5 种叶型）

| 类型 | `curve_type` | 说明 |
|---|---|---|
| 单圆弧 | `arc` | 端点切线法求圆心，退化时回退对数螺旋 |
| 对数螺旋 | `log_spiral` | \(r=r_1\exp(\theta\tan\beta_m)\)，\(\beta_m=(\beta_1+\beta_2)/2\) |
| 三次贝塞尔 | `bezier` | 控制点由进出口切线构造 |
| C 型（前弯） | `c` | \(\beta\) 从 \(\beta_1\) 单调增至 \(\beta_2\)（可跨 90°） |
| S 型（反曲） | `s` | \(\beta\) 先增后减再增至 \(\beta_2\)，数值积分 \(\mathrm{d}\theta/\mathrm{d}r=\cot\beta/r\) |

叶片厚度 \(t\) 沿中弧线法向两侧偏移，生成压力面/吸力面。

#### 3D 展向扭转

`build_blade_3d` 将 2D 截面沿叶宽方向按 `twist_angle` 线性扭转，输出 hub→shroud 的多个截面。

#### 蜗壳与集流器

`build_volute` 用对数螺旋生成蜗壳型线（面积比 ≈4），含舌部（间隙 `cut_off_gap`）；`build_inlet` 生成入口喇叭口。蜗壳对静压的贡献体现在气动模型的 \(\eta_{vol}\)。

---

### 2.4 单位与符号约定

| 量 | 单位 |
|---|---|
| 长度 | 米 (m)（界面输入用 mm，内部乘 0.001） |
| 流量 | m³/s（界面可选 m³/h、CFM；1 m³/s = 2118.88 CFM） |
| 压力 | Pa |
| 功率 | W |
| 转速 | rpm |
| 角度 | 度 (deg)，内部计算转弧度 |
| 声级 | dB / dBA（re 1e-12 W / 20e-6 Pa） |

---

## 3. 性能评估与"可送达风量"

`fan.performance.evaluate(fan, op)` 串联气动 + 声学，返回完整 `PerformanceResult`。

**可送达风量（delivered capacity）** \(Q^*\)：在同转速下扫描流量区间（默认 0.02~8×设计流量），取满足全部约束的**最大流量**：

\[
Q^* = \max Q \quad\text{s.t.}\quad
\begin{cases}
\Delta p_s(Q) \ge \Delta p_{s,design} \\
L_p(Q) \le \text{噪音预算} \\
\eta(Q) \ge \text{最低效率}
\end{cases}
\]

约束违反量 `violation(metrics, constraints)` 采用归一化违反度（超过阈值的相对偏差），供优化算法做可行性判定。

---

## 4. 优化算法

### 4.1 NSGA-II 多目标遗传算法（`fan/optimization.py`）

经典 NSGA-II，**可行性优先**：

- **非支配排序（fast non-dominated sort）**：按 Pareto 支配关系分层。
- **拥挤距离（crowding distance）**：维持前沿多样性。
- **选择**：二元锦标赛（先比 rank，再比拥挤距离）。
- **交叉**：SBX（模拟二进制交叉）。
- **变异**：多项式变异（polynomial mutation）。
- **可行性处理**：可行解恒优于不可行解；不可行解按约束违反量 cv 排序。

已通过 toy 双目标收敛验证（解析前沿偏差在机器精度内）。

### 4.2 REINFORCE 策略梯度强化学习（`run_rl_optimization`）

- 将设计向量归一化到 [0,1]，用**高斯策略** \(\pi_\theta(a|s)=\mathcal{N}(\mu_\theta, \sigma)\) 采样候选。
- 奖励 = 归一化目标的**加权和**（`weights = 1/n_obj`），不可行解给负奖励。
- 用策略梯度上升更新 \(\mu_\theta\)（`lr`、`std` 可调）。
- 每次迭代采样 `episodes_per_iter` 个候选，奖励随代数单调上升、收敛到可行解。

### 4.3 RBF 代理模型加速（可选）

当真实评估达到一定数量后，用**径向基函数（RBF）**拟合 objectives/cv，以概率替代昂贵的真实评估，加速大种群/多代优化。默认开启，可关。

### 4.4 优化变量与编码

**寻优只动叶型型线，外形尺寸为用户固定输入（不参与寻优）。**

| 变量 | 默认边界 | 类型 |
|---|---|---|
| 进口安装角 β1 | 10 ~ 70 ° | 连续 |
| 出口安装角 β2 | 40 ~ 160 ° | 连续 |
| 3D 展向扭转角 twist | −20 ~ 20 ° | 连续 |
| 叶型类型 curve_type | arc/log_spiral/bezier/c/s | 离散（5 选 1） |

- 编码：连续变量归一化到 [0,1]；离散变量用 `decode_vector` 四舍五入/映射（categorical 按区间映射到选项）。
- `FanSpec.from_vector / to_vector` 负责 几何 ↔ 向量 的互转。

### 4.5 两种寻优模式

| 模式 | 语义 | 目标 |
|---|---|---|
| **最大风量设计** `max_flow` | 同转速、同噪音预算下求最大可送达风量 | 目标 = `delivered_capacity` 的 \(Q^*\) + 用户选的效率/噪音 |
| **固定工作点设计** `fixed_point` | 给定流量+静压，匹配工作点 | **目标[0] = 静压匹配**（最小化 \(\|\Delta p_s - \Delta p_{s,design}\|\)），+ 用户选的效率/噪音 |

**固定工作点模式**（用户当前主要用途）：
- 在固定设计流量下评估；
- **自动**把"静压匹配目标值"作为首要目标，无需手选；
- 尺寸（D2/D1/叶宽/叶厚/Z/间隙）保持用户输入不变；
- 若目标静压不可达（转速/尺寸限制），优化器会**逼近最近可达值**并展示偏差。

---

## 5. 模型标定与已知局限

### 需标定的经验系数（针对具体风机）

| 系数 | 位置 | 当前值 | 影响 |
|---|---|---|---|
| 峰值水力效率 η_max | `_eta_max` | 0.60~0.72 | 轴功率/功耗 |
| 蜗壳恢复率 η_vol | `_VOLUTE_RECOVERY` | 0.60 | 静压预测 |
| 比声功率级 Ks0 | `KS_BASE` | 40 dB | 噪音量级 |
| 关阀功耗比例 | `predict()` 内 | 0.35 | Q=0 轴功率 |

> **建议**：若有实测 P-Q 曲线、峰值效率、噪音，可用这些系数反标定，使模型贴合具体风机。

### 已知局限

1. **1D 简化**：无叶间流道三维效应、无泄漏/二次流细节，精度有限，适合方案筛选而非最终定型。
2. **前弯 C/S 型 P-Q 驼峰**：真实前弯风机的"上升-下陷"驼峰/谷形状在 1D 下只能近似，峰值位置可能偏离。
3. **效率**：小尺寸低雷诺数风机（如笔记本风扇）真实峰值效率仅 0.2~0.4，低于模型的 0.6~0.72，功耗会被低估。
4. **噪音**：经验法只给量级，未含进气格栅、背压、谐波等；精确值需 CFD/实验。
5. **Q=0 关阀功率**：用常数比例近似，真实关阀功耗 30~50% 且随设计变化。
6. **STEP 导出**：`FACETED_BREP`（三角面片实体）每片叶片为独立实体；某些 CAD（如中望3D）对极密网格导入慢，已用粗网格（≈1.3 MB）。

---

## 6. 文件索引

| 文件 | 内容 |
|---|---|
| `fan/core.py` | 数据契约、单位、`DEFAULT_VARIABLES`、版本号 `APP_VERSION` |
| `fan/aerodynamics.py` | 一维气动（Euler + 滑移 + 效率 + 蜗壳恢复） |
| `fan/acoustics.py` | 经验声学（Lw / Lp / BPF / A 计权） |
| `fan/geometry.py` | 5 种叶型、3D 扭转、蜗壳、集流器 |
| `fan/performance.py` | 统一评估入口 + `delivered_capacity` |
| `fan/optimization.py` | NSGA-II、REINFORCE、RBF 代理、两种模式 |
| `fan/step_export.py` | STL / STEP(FACETED_BREP) / CSV 导出 |
| `fan/cfd_export.py` | OpenFOAM 算例 / CFX 指南导出 |
| `app.py` / `ui/views.py` | Streamlit 界面 |
| `cli.py` | 命令行工具 |
| `docs/fan-core.js` | 纯前端 JS 移植（算法逐公式对齐） |
| `docs/index.html` | 网页版界面 |
| `docs/verify.mjs` | 网页版 Node 数值校验（20 项） |
| `tests/` | Python 单元/集成测试（27 项） |
