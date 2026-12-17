"""离心风扇叶型设计与优化 —— Streamlit Web 界面入口。

运行方式：streamlit run app.py
界面全部为中文，输入集中在左侧 st.sidebar，主区用 st.tabs 分 5 个标签页。
plotly 为可选依赖：若可用则绘制交互曲线/散点，否则回退到 fan.viz 的纯 SVG。
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(layout="wide", page_title="离心风扇叶型设计与优化")

# plotly 可选导入：失败时回退到 viz 的 SVG
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    HAS_PLOTLY = True
except Exception:  # pragma: no cover
    HAS_PLOTLY = False

import pandas as pd

from ui import views
from fan.core import APP_VERSION

# ---------------------------------------------------------------------------
# 常量 / 标签
# ---------------------------------------------------------------------------
CURVE_LABELS = {
    "arc": "单圆弧",
    "log_spiral": "对数螺旋线",
    "bezier": "三次贝塞尔",
    "c": "C 型（前弯）",
    "s": "S 型（反曲）",
}
CURVE_OPTIONS = list(CURVE_LABELS.keys())

MM_TO_M = 1e-3
M3H_TO_M3S = 1.0 / 3600.0
M3S_TO_CFM = 2118.88
CFM_TO_M3S = 1.0 / 2118.88

# 设计变量边界元数据：(变量名, 显示标签, 单位类型, 默认最小(显示), 默认最大(显示))
# 注：寻优变量仅为叶型型线（进出口角/扭转/叶型类型）；外形尺寸为用户固定输入，不参与寻优。
_VAR_META = [
    ("inlet_angle", "进口角 β1", "deg", 10.0, 70.0),
    ("outlet_angle", "出口角 β2", "deg", 40.0, 160.0),
    ("twist_angle", "扭转角 twist", "deg", -20.0, 20.0),
]


# ---------------------------------------------------------------------------
# 结果格式化 / DataFrame 构造（不依赖 streamlit 状态）
# ---------------------------------------------------------------------------
def _metric_rows(metrics: dict) -> list:
    """把 SI 指标字典格式化为 (指标, 数值, 单位) 列表，供 st.table 展示。"""
    q = float(metrics.get("flow_rate", 0.0))
    return [
        ("风量 Q", f"{q:.4f}", "m³/s"),
        ("风量 Q", f"{q * 3600.0:.2f}", "m³/h"),
        ("风量 Q", f"{q * M3S_TO_CFM:.1f}", "CFM"),
        ("全压 Δp_t", f"{metrics.get('total_pressure', 0.0):.2f}", "Pa"),
        ("静压 Δp_s", f"{metrics.get('static_pressure', 0.0):.2f}", "Pa"),
        ("轴功率 P", f"{metrics.get('shaft_power', 0.0):.3f}", "W"),
        ("全压效率 η", f"{metrics.get('efficiency', 0.0) * 100.0:.2f}", "%"),
        ("比转速 n_s", f"{metrics.get('specific_speed', 0.0):.2f}", "-"),
        ("声功率级 Lw", f"{metrics.get('sound_power_level', 0.0):.2f}", "dB"),
        ("声压级 Lp(@1m)", f"{metrics.get('sound_pressure_level_1m', 0.0):.2f}", "dBA"),
        ("叶片通过频率 BPF", f"{metrics.get('bpf_hz', 0.0):.1f}", "Hz"),
    ]


def _solution_dataframe(solutions: list) -> pd.DataFrame:
    """把 Pareto 解列表（fan + metrics）转成中文列名的 DataFrame。"""
    rows = []
    for i, sol in enumerate(solutions, 1):
        fan = sol["fan"]
        m = sol["metrics"]
        rows.append(
            {
                "方案": i,
                "叶型": CURVE_LABELS.get(fan.curve_type, fan.curve_type),
                "外径 D2 (mm)": round(fan.outer_diameter * 1000.0, 2),
                "内径 D1 (mm)": round(fan.inner_diameter * 1000.0, 2),
                "叶宽 b (mm)": round(fan.blade_width * 1000.0, 2),
                "叶片数 Z": int(fan.blade_count),
                "进口角 β1 (°)": round(fan.inlet_angle, 1),
                "出口角 β2 (°)": round(fan.outlet_angle, 1),
                "扭转角 twist (°)": round(fan.twist_angle, 1),
                "风量 Q (m³/h)": round(m.get("flow_rate", 0.0) * 3600.0, 2),
                "风量 Q (CFM)": round(m.get("flow_rate", 0.0) * M3S_TO_CFM, 1),
                "全压 (Pa)": round(m.get("total_pressure", 0.0), 1),
                "静压 (Pa)": round(m.get("static_pressure", 0.0), 1),
                "轴功率 (W)": round(m.get("shaft_power", 0.0), 2),
                "效率 (%)": round(m.get("efficiency", 0.0) * 100.0, 2),
                "比转速 n_s": round(m.get("specific_speed", 0.0), 2),
                "声功率级 Lw (dB)": round(m.get("sound_power_level", 0.0), 1),
                "声压级 Lp@1m (dBA)": round(m.get("sound_pressure_level_1m", 0.0), 1),
                "BPF (Hz)": round(m.get("bpf_hz", 0.0), 1),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 侧边栏：参数输入（单位转 SI）
# ---------------------------------------------------------------------------
def _render_sidebar() -> dict:
    """渲染侧边栏，返回统一参数 dict（SI 单位）。"""
    st.sidebar.title("⚙️ 输入参数")

    # —— 叶型型线（寻优对象）——
    with st.sidebar.expander("叶型几何参数（型线）", expanded=True):
        beta1 = st.number_input("进口安装角 β1 (°)", value=30.0, step=1.0)
        beta2 = st.number_input("出口安装角 β2 (°)", value=62.0, step=1.0)
        curve_type = st.selectbox(
            "叶型类型",
            options=CURVE_OPTIONS,
            format_func=lambda c: CURVE_LABELS.get(c, c),
        )
        twist = st.number_input(
            "3D 展向扭转角 twist (°)",
            value=0.0, step=0.5,
            help="β1/β2 从轮毂(0)到前盘(1)的线性变化量，用于三维扭转叶片；0 为二维直叶片",
        )

    # —— 工况 ——
    with st.sidebar.expander("工况参数", expanded=True):
        q_unit = st.selectbox("设计流量单位", ["m³/h", "CFM", "m³/s"], index=0)
        q_defaults = {"m³/h": 72.0, "CFM": 42.4, "m³/s": 0.02}
        q_val = st.number_input(
            f"设计流量 Q ({q_unit})", min_value=0.0, value=q_defaults[q_unit],
            step=1.0 if q_unit != "m³/s" else 0.001,
            help="内部按 m³/s 计算",
        )
        if q_unit == "CFM":
            q_m3s = q_val * CFM_TO_M3S
        elif q_unit == "m³/s":
            q_m3s = q_val
        else:
            q_m3s = q_val * M3H_TO_M3S
        st.caption(f"= {q_m3s:.5f} m³/s = {q_m3s * M3S_TO_CFM:.1f} CFM = {q_m3s * 3600.0:.1f} m³/h")
        dp_pa = st.number_input("设计静压 Δp (Pa)", min_value=0.0, value=80.0, step=1.0)
        rpm = st.number_input("转速 n (rpm)", min_value=1.0, value=3000.0, step=100.0)
        rho = st.number_input("空气密度 ρ (kg/m³)", min_value=0.01, value=1.2, step=0.01)

    # —— 优化设置 ——
    with st.sidebar.expander("优化设置", expanded=True):
        mode = st.selectbox(
            "寻优模式",
            options=["max_flow", "fixed_point"],
            format_func=lambda m: "最大风量设计" if m == "max_flow" else "固定工作点设计",
            help="固定工作点设计：自动以「静压匹配目标值」为首要目标，再最大化效率/最小化噪音",
        )
        if mode == "fixed_point":
            st.caption("固定工作点模式：自动匹配目标静压（首要目标），下面选择次要目标")
            objectives = st.multiselect(
                "次要优化目标",
                options=["效率最大化", "噪音最小化"],
                default=["效率最大化"],
            )
        else:
            objectives = st.multiselect(
                "优化目标（可多选）",
                options=list(views.OBJECTIVE_OPTIONS.keys()),
                default=["风量最大化", "效率最大化"],
            )
        method = st.selectbox(
            "优化方法",
            options=["nsga2", "rl"],
            format_func=lambda m: "NSGA-II 遗传算法" if m == "nsga2" else "强化学习 (REINFORCE)",
        )
        if mode == "fixed_point":
            st.caption(f"目标静压 = 设计静压 {dp_pa:.1f} Pa（自动匹配，尽量接近）")
        else:
            st.caption(f"最低静压约束 = 设计静压 {dp_pa:.1f} Pa（优化方案静压须 ≥ 此值）")
        use_noise = st.checkbox("启用噪音预算约束", value=True)
        noise_budget = None
        if use_noise:
            noise_budget = st.number_input("噪音预算 Lp@1m (dBA)", value=65.0, step=0.5)
        use_eff = st.checkbox("启用最低效率约束", value=False)
        min_eff = None
        if use_eff:
            min_eff_pct = st.number_input("最低效率 η (%)", min_value=0.0, value=60.0, step=1.0)
            min_eff = min_eff_pct / 100.0
        pop_size = st.number_input("种群大小", min_value=8, max_value=500, value=40, step=4)
        generations = st.number_input("代数", min_value=1, max_value=1000, value=40, step=5)
        use_rbf = st.checkbox("使用 RBF 代理模型", value=True)
        seed = st.number_input("随机种子", min_value=0, max_value=2**31 - 1, value=42, step=1)

    # —— 叶轮尺寸（给定约束，与型线几何分开）——
    with st.sidebar.expander("叶轮参数（尺寸约束）", expanded=True):
        st.caption("外形尺寸作为寻优的给定约束（固定，不参与型线寻优）")
        d2_mm = st.number_input("叶轮外径 D2 (mm)", min_value=1.0, value=120.0, step=1.0)
        d1_mm = st.number_input("叶轮内径 D1 (mm)", min_value=1.0, value=60.0, step=1.0)
        b_mm = st.number_input("叶宽 b (mm)", min_value=0.1, value=25.0, step=0.5)
        t_mm = st.number_input("叶片厚度 t (mm)", min_value=0.01, value=1.2, step=0.1)
        z = st.number_input("叶片数 Z", min_value=3, max_value=99, value=11, step=1)
        gap_mm = st.number_input("蜗壳舌部间隙 δ (mm)", min_value=0.1, value=6.0, step=0.5)

    # —— 设计变量边界（约束）——
    with st.sidebar.expander("优化变量边界（约束）", expanded=False):
        st.caption("外形尺寸 + 型线均参与寻优；最小=最大表示固定该量；叶型类型(arc/对数螺旋/贝塞尔/C/S)自动 5 选 1。")
        var_bounds = {}
        for name, label, unit, lo_d, hi_d in _VAR_META:
            scale = MM_TO_M if unit == "mm" else 1.0
            step = 0.1 if unit == "mm" else 1.0
            c1, c2 = st.columns(2)
            with c1:
                lo = st.number_input(f"{label} 最小", value=float(lo_d), step=step)
            with c2:
                hi = st.number_input(f"{label} 最大", value=float(hi_d), step=step)
            lo_si, hi_si = lo * scale, hi * scale
            var_bounds[name] = (min(lo_si, hi_si), max(lo_si, hi_si))

    return {
        # 叶型（SI：m / deg）
        "outer_diameter": d2_mm * MM_TO_M,
        "inner_diameter": d1_mm * MM_TO_M,
        "blade_width": b_mm * MM_TO_M,
        "blade_count": int(z),
        "inlet_angle": float(beta1),
        "outlet_angle": float(beta2),
        "blade_thickness": t_mm * MM_TO_M,
        "cut_off_gap": gap_mm * MM_TO_M,
        "curve_type": curve_type,
        "twist_angle": float(twist),
        # 工况（SI）
        "design_flow": q_m3s,
        "design_pressure": float(dp_pa),
        "rotational_speed": float(rpm),
        "rho": float(rho),
        # 优化
        "objectives": objectives,
        "min_static_pressure": float(dp_pa),
        "noise_budget": noise_budget,
        "min_efficiency": min_eff,
        "pop_size": int(pop_size),
        "generations": int(generations),
        "use_rbf": use_rbf,
        "seed": int(seed),
        "method": method,
        "mode": mode,
        "var_bounds": var_bounds,
    }


# ---------------------------------------------------------------------------
# 标签页 1：叶型设计
# ---------------------------------------------------------------------------
def _tab_blade(params: dict):
    st.subheader("叶型几何预览")
    try:
        design = views.run_design(params)
    except ValueError as e:
        st.error(f"几何参数不合法：{e}")
        return

    geo = design["geometry"]
    c1, c2, c3 = st.columns(3)
    c1.metric("弦长 c", f"{geo['chord'] * 1000.0:.2f} mm")
    c2.metric("稠度 σ", f"{geo['solidity']:.3f}")
    c3.metric("内外径比 D1/D2", f"{geo['diameter_ratio']:.3f}")

    svg = design["blade_svg"]
    if svg:
        st.markdown(svg, unsafe_allow_html=True)
    else:
        st.warning("叶型 SVG 不可用（fan.viz.blade_svg 未安装或尚未就绪）。")

    st.subheader("3D 叶型导出（STEP / STL / CSV）")
    try:
        step_data = views.export_blade_surfaces(params, kind="step")
        stl_data = views.export_blade_surfaces(params, kind="stl")
        csv_data = views.export_blade_surfaces(params, kind="csv")
    except Exception as e:
        step_data = stl_data = csv_data = None
        st.error(f"3D 导出生成失败：{e}")
    c1, c2, c3 = st.columns(3)
    with c1:
        if step_data is not None:
            st.download_button("⬇ 下载 STEP (.stp)", data=step_data,
                               file_name="fan_blade.stp", mime="application/step")
    with c2:
        if stl_data is not None:
            st.download_button("⬇ 下载 STL (.stl)", data=stl_data,
                               file_name="fan_blade.stl", mime="model/stl")
    with c3:
        if csv_data is not None:
            st.download_button("⬇ 下载 CSV (.csv)", data=csv_data,
                               file_name="fan_blade.csv", mime="text/csv")

    st.subheader("蜗壳与集流器")
    try:
        from fan import viz
        st.markdown(viz.volute_svg(design["fan"]), unsafe_allow_html=True)
    except Exception as e:
        st.warning(f"蜗壳草图不可用：{e}")

    st.subheader("OpenFOAM 案例导出")
    try:
        of_zip = views.export_openfoam_zip(params)
        st.download_button("⬇ 下载 OpenFOAM 案例 (.zip)", data=of_zip,
                           file_name="openfoam_case.zip", mime="application/zip")
    except Exception as e:
        st.error(f"OpenFOAM 案例生成失败：{e}")


# ---------------------------------------------------------------------------
# 标签页 2：工况与性能
# ---------------------------------------------------------------------------
def _tab_performance(params: dict):
    st.subheader("性能指标")
    try:
        design = views.run_design(params)
    except ValueError as e:
        st.error(f"几何参数不合法：{e}")
        return

    metrics = design["metrics"]
    st.table(pd.DataFrame(_metric_rows(metrics), columns=["指标", "数值", "单位"]))

    st.subheader("性能特性曲线")

    try:
        curve = views.perf_curve_data(params)
    except ValueError as e:
        st.error(f"几何参数不合法：{e}")
        return
    except Exception as e:
        st.error(f"性能曲线计算失败：{e}")
        return

    flows = curve["flows"]
    total_p = curve["total_pressure"]
    static_p = curve["static_pressure"]
    power = curve["power"]
    eff = curve["efficiency"]

    plotly_ok = False
    if HAS_PLOTLY:
        try:
            fig = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                subplot_titles=("压力特性曲线", "功率特性曲线", "效率特性曲线"),
                vertical_spacing=0.08,
            )
            fig.add_trace(
                go.Scatter(x=flows, y=total_p, mode="lines", name="全压 Δp_t (Pa)"),
                row=1, col=1,
            )
            fig.add_trace(
                go.Scatter(x=flows, y=static_p, mode="lines", name="静压 Δp_s (Pa)"),
                row=1, col=1,
            )
            fig.add_trace(
                go.Scatter(x=flows, y=power, mode="lines", name="轴功率 P (W)"),
                row=2, col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=flows, y=[v * 100.0 for v in eff], mode="lines",
                    name="效率 η (%)",
                ),
                row=3, col=1,
            )
            fig.update_layout(
                height=640,
                hovermode="x unified",
                xaxis3_title="流量 Q (m³/s)",
                yaxis_title="压力 (Pa)",
                yaxis2_title="功率 (W)",
                yaxis3_title="效率 (%)",
            )
            st.plotly_chart(fig, use_container_width=True)
            plotly_ok = True
        except Exception:
            plotly_ok = False

    if not plotly_ok:
        svg = views.render_curve_svg(
            flows,
            [("全压 Δp_t (Pa)", total_p), ("静压 Δp_s (Pa)", static_p)],
        )
        if svg:
            st.markdown(svg, unsafe_allow_html=True)
        else:
            st.warning("交互图与 SVG 均不可用，请安装 plotly 或确认 fan.viz 就绪。")
            st.dataframe(
                pd.DataFrame(
                    {
                        "流量 Q (m³/s)": flows,
                        "全压 (Pa)": total_p,
                        "静压 (Pa)": static_p,
                        "轴功率 (W)": power,
                        "效率": eff,
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# 标签页 3：优化
# ---------------------------------------------------------------------------
def _tab_optimize(params: dict):
    st.subheader("多目标优化")
    if not params["objectives"]:
        st.warning("请先在左侧「优化设置」中至少选择一个优化目标。")
        return

    obj_n = len(params["objectives"])
    one_vs_multi = "多目标 Pareto" if obj_n > 1 else "单目标"
    st.caption(
        f"目标：{'、'.join(params['objectives'])}（{one_vs_multi}）；"
        f"种群 {params['pop_size']} × 代数 {params['generations']}；"
        f"{'启用' if params['use_rbf'] else '不使用'} RBF 代理。"
    )

    if st.button("🚀 开始优化", type="primary"):
        progress_bar = st.progress(0.0, text="优化准备中…")
        status = st.empty()

        def progress_cb(info):
            total = float(params["generations"])
            gen = None
            feasible = None
            best_f0 = None
            if isinstance(info, dict):
                gen = info.get(
                    "generation", info.get("gen", info.get("iter", info.get("n_gen")))
                )
                total = float(
                    info.get(
                        "total_generations",
                        info.get("total", info.get("max_gen", total)),
                    )
                )
                feasible = info.get("feasible_count", info.get("feasible"))
                best_f0 = info.get("best_f0", info.get("best_objective"))
            elif isinstance(info, (tuple, list)) and len(info) >= 1:
                gen = info[0]
                if len(info) >= 2:
                    feasible = info[1]
                if len(info) >= 3:
                    best_f0 = info[2]
            else:
                gen = info
            try:
                gen = float(gen)
            except (TypeError, ValueError):
                gen = None
            if gen is None:
                return
            frac = max(0.0, min(1.0, gen / max(total, 1.0)))
            progress_bar.progress(frac, text=f"第 {int(gen)}/{int(total)} 代")
            extra = ""
            if feasible is not None:
                extra += f" | 可行 {feasible}/{params['pop_size']}"
            if best_f0 is not None:
                extra += f" | 目标0最优 {best_f0:.4g}"
            status.text(f"正在评估第 {int(gen)} 代 …{extra}")

        try:
            with st.spinner("优化运行中…"):
                result = views.run_optimize(params, progress_cb=progress_cb,
                                     method=params.get("method", "nsga2"),
                                     mode=params.get("mode", "max_flow"))
            st.session_state["opt_result"] = result
            st.session_state["opt_params"] = params
        except ValueError as e:
            st.error(f"优化配置错误：{e}")
            return
        except Exception as e:
            st.error(f"优化失败：{e}")
            return

        progress_bar.progress(1.0, text="优化完成 ✔")
        status.text("优化完成，结果见下方。")

    result = st.session_state.get("opt_result")
    if result is None:
        st.info("点击「开始优化」运行优化，结果将显示在此处。")
        return

    solutions = views.pareto_solutions(result)
    if not solutions:
        st.warning("未能从优化结果中解析出 Pareto 前沿（请检查 fan.optimization 返回结构）。")
        return

    st.subheader("Pareto 前沿")
    _render_pareto_front(solutions, params["objectives"])

    st.subheader("最优方案表")
    st.dataframe(_solution_dataframe(solutions), use_container_width=True, hide_index=True)


def _render_pareto_front(solutions: list, objectives: list):
    """绘制 Pareto 前沿：plotly 可用则交互散点，否则回退 viz SVG。"""
    labels = list(objectives)
    keys = [views.OBJECTIVE_OPTIONS[l][0] for l in labels]
    xs = [sol["metrics"].get(keys[0], 0.0) for sol in solutions]
    ys = [sol["metrics"].get(keys[1], 0.0) for sol in solutions] if len(keys) > 1 else None
    zs = [sol["metrics"].get(keys[2], 0.0) for sol in solutions] if len(keys) > 2 else None

    if HAS_PLOTLY and ys is not None:
        try:
            fig = go.Figure()
            if zs is not None:
                fig.add_trace(
                    go.Scatter3d(
                        x=xs, y=ys, z=zs, mode="markers",
                        marker=dict(size=6, color=zs, colorscale="Viridis", showscale=True),
                    )
                )
                fig.update_layout(
                    height=460,
                    scene=dict(
                        xaxis_title=labels[0],
                        yaxis_title=labels[1],
                        zaxis_title=labels[2],
                    ),
                )
            else:
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(size=8)))
                fig.update_layout(height=420, xaxis_title=labels[0], yaxis_title=labels[1])
            st.plotly_chart(fig, use_container_width=True)
            return
        except Exception:
            pass

    svg = views.render_pareto_svg(solutions, labels)
    if svg:
        st.markdown(svg, unsafe_allow_html=True)
    else:
        st.caption("未检测到 plotly / viz.pareto_svg，以下表展示 Pareto 前沿。")
        st.dataframe(_solution_dataframe(solutions), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# 标签页 4：结果对比
# ---------------------------------------------------------------------------
def _tab_compare():
    st.subheader("Pareto 方案对比")
    result = st.session_state.get("opt_result")
    if result is None:
        st.info("请先在「优化」标签页运行优化。")
        return

    solutions = views.pareto_solutions(result)
    if not solutions:
        st.warning("未能从优化结果中解析出 Pareto 前沿。")
        return

    st.dataframe(_solution_dataframe(solutions), use_container_width=True, hide_index=True)

    st.markdown("**勾选要对比的方案：**")
    show_n = min(len(solutions), 12)
    cols = st.columns(min(4, show_n))
    selected_idx = []
    for i in range(show_n):
        with cols[i % len(cols)]:
            if st.checkbox(f"方案 {i + 1}", key=f"cmp_{i}"):
                selected_idx.append(i)

    if not selected_idx:
        return

    sel_solutions = [solutions[i] for i in selected_idx]
    st.markdown("**选中方案对比表**")
    st.dataframe(_solution_dataframe(sel_solutions), use_container_width=True, hide_index=True)

    st.markdown("**选中方案叶型**")
    blade_cols = st.columns(len(sel_solutions))
    for c, sol in zip(blade_cols, sel_solutions):
        with c:
            fan = sol["fan"]
            svg = views.render_blade_svg(fan)
            if svg:
                st.markdown(svg, unsafe_allow_html=True)
            else:
                st.caption(
                    f"叶型 {CURVE_LABELS.get(fan.curve_type, fan.curve_type)} "
                    f"(D2={fan.outer_diameter * 1000.0:.0f}mm, Z={fan.blade_count})"
                )

    csv = _solution_dataframe(sel_solutions).to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇ 导出选中方案 CSV",
        data=csv,
        file_name="pareto_compare.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# 标签页 5：说明
# ---------------------------------------------------------------------------
def _tab_help():
    st.markdown(
        """
## 模型假设与使用流程

本工具对离心风扇叶轮做**一维稳态气动 + 经验声学**快速评估与多目标优化，
用于方案初步筛选，不代表高保真 CFD 结果。

### 主要模型假设
- **一维流动**：以平均流道速度/速度三角形估算全压、静压与轴功率；
- **不可压缩空气**：密度默认 1.2 kg/m³，粘度取标准值；
- **经验声学模型**：由叶片数、转速、叶尖周速与流量等估算声功率级 Lw，
  再换算到 1 m 处声压级 Lp（dBA），叶片通过频率 BPF = Z·n/60；
- **叶型参数化**：支持单圆弧 / 对数螺旋线 / 三次贝塞尔三种型线；
- **准稳态**：忽略非设计工况下的流场分离等非线性效应。

### 使用流程
1. **叶型设计**：在左侧输入几何参数，查看叶型 SVG 与弦长、稠度、内外径比；
2. **工况与性能**：输入设计流量、静压、转速与密度，查看性能指标与特性曲线；
3. **优化**：勾选目标（风量/效率/噪音）并设置约束与算法参数，运行多目标优化；
4. **结果对比**：勾选 Pareto 前沿上的若干方案进行表格与叶型对比，并导出 CSV；
5. 所有输入集中在左侧边栏，随时修改后各标签页会实时刷新（优化需重新运行）。

> 提示：设计静压即优化时的最低静压约束（≥设计值）；噪音预算与最低效率
> 关闭对应约束时不生效。结果仅供工程初选参考。
        """
    )


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main():
    params = _render_sidebar()

    st.title(f"离心风扇叶型设计与优化  `v{APP_VERSION}`")
    st.caption("一维气动+声学快速评估 · 多目标遗传优化 · 中文界面")

    tab_blade, tab_perf, tab_opt, tab_cmp, tab_help = st.tabs(
        ["叶型设计", "工况与性能", "优化", "结果对比", "说明"]
    )
    with tab_blade:
        _tab_blade(params)
    with tab_perf:
        _tab_performance(params)
    with tab_opt:
        _tab_optimize(params)
    with tab_cmp:
        _tab_compare()
    with tab_help:
        _tab_help()


if __name__ == "__main__":
    main()