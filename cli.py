#!/usr/bin/env python3
"""命令行入口 + 自包含 HTML 报告（仅 argparse + numpy，无第三方绘图包）。

示例：
  python cli.py --mode design --Q 0.02 --P 80 --rpm 3000 --D2 0.12 --D1 0.06 \
      --b 0.025 --Z 11 --beta1 30 --beta2 62 --report fan_report.html

  python cli.py --mode optimize --Q 0.02 --P 80 --rpm 3000 --noise-budget 55 \
      --pop 60 --gen 60 --report fan_opt_report.html

报告写入项目根目录（相对路径自动解析到项目根），打印绝对路径。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from fan.core import (
    FanSpec,
    OperatingPoint,
    Constraint,
    Objective,
    ProblemSpec,
    DEFAULT_VARIABLES,
    APP_VERSION,
)
from fan import viz

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=f"离心风扇叶型设计/优化命令行工具 v{APP_VERSION}（numpy only，报告为自包含 HTML）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", choices=["design", "optimize"], default="design",
                   help="运行模式：design=单点设计评估；optimize=多目标优化")
    p.add_argument("--Q", type=float, default=0.02, help="设计流量 Q [m^3/s]")
    p.add_argument("--P", type=float, default=80.0, help="设计静压 Δp [Pa]")
    p.add_argument("--rpm", type=float, default=3000.0, help="转速 n [rpm]")
    p.add_argument("--noise-budget", type=float, default=65.0, help="噪音预算 Lp(1m) [dBA]")
    # 几何参数
    p.add_argument("--D2", type=float, default=0.120, help="叶轮外径 [m]")
    p.add_argument("--D1", type=float, default=0.060, help="叶轮内径 [m]")
    p.add_argument("--b", type=float, default=0.025, help="叶轮出口叶宽 [m]")
    p.add_argument("--Z", type=int, default=11, help="叶片数")
    p.add_argument("--beta1", type=float, default=30.0, help="进口安装角 [°]")
    p.add_argument("--beta2", type=float, default=62.0, help="出口安装角 [°]")
    p.add_argument("--curve", choices=["arc", "log_spiral", "bezier", "c", "s"],
                   default="arc", help="叶型型线：arc=单圆弧 / log_spiral=对数螺旋 / "
                                      "bezier=贝塞尔 / c=C型(前弯) / s=S型(反曲)")
    p.add_argument("--twist", type=float, default=0.0,
                   help="3D 展向扭转角 [°]（β1/β2 从轮毂到前盘线性变化量）")
    p.add_argument("--thickness", type=float, default=0.0012, help="叶片厚度 [m]")
    p.add_argument("--gap", type=float, default=0.006, help="蜗壳舌部间隙 δ [m]")
    # 优化参数
    p.add_argument("--pop", type=int, default=60, help="优化种群规模")
    p.add_argument("--gen", type=int, default=60, help="优化代数")
    p.add_argument("--report", type=str, default=None,
                   help="报告输出路径（相对路径解析到项目根目录）")
    # 3D 导出
    p.add_argument("--export-step", type=str, default=None,
                   help="导出单叶片 STEP 文件（.stp/.step，相对路径解析到项目根目录）")
    p.add_argument("--export-stl", type=str, default=None,
                   help="导出单叶片 STL 文件（.stl，相对路径解析到项目根目录）")
    p.add_argument("--export-csv", type=str, default=None,
                   help="导出叶型参数+3D点云 CSV 文件（.csv，相对路径解析到项目根目录）")
    p.add_argument("--export-openfoam", type=str, default=None,
                   help="导出 OpenFOAM 案例目录（相对路径解析到项目根目录）")
    return p


def resolve_report(path: str) -> str:
    """相对路径解析到项目根目录；返回绝对路径。"""
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_DIR, path)


def default_report(mode: str) -> str:
    return "fan_report.html" if mode == "design" else "fan_opt_report.html"


def make_fan(args) -> FanSpec:
    return FanSpec(
        outer_diameter=args.D2,
        inner_diameter=args.D1,
        blade_width=args.b,
        blade_count=int(args.Z),
        inlet_angle=args.beta1,
        outlet_angle=args.beta2,
        blade_thickness=args.thickness,
        curve_type=getattr(args, "curve", "arc"),
        twist_angle=getattr(args, "twist", 0.0),
        cut_off_gap=args.gap,
    )


def make_op(args) -> OperatingPoint:
    return OperatingPoint(
        design_flow=args.Q,
        design_pressure=args.P,
        rotational_speed=args.rpm,
        max_sound_level=args.noise_budget,
    )


# ---------------------------------------------------------------------------
# HTML 片段生成
# ---------------------------------------------------------------------------
def _metric_table_html(title: str, fan: FanSpec, metrics: dict) -> str:
    """生成指标 + 几何参数的 HTML 表格。"""
    def num(v, digits=4):
        try:
            return f"{float(v):.{digits}g}"
        except (TypeError, ValueError):
            return str(v)

    perf_rows = [
        ("流量 Q [m³/s]", num(metrics.get("flow_rate", float("nan")))),
        ("全压 Δp_t [Pa]", num(metrics.get("total_pressure", float("nan")))),
        ("静压 Δp_s [Pa]", num(metrics.get("static_pressure", float("nan")))),
        ("轴功率 P [W]", num(metrics.get("shaft_power", float("nan")))),
        ("全压效率 η", num(metrics.get("efficiency", float("nan")))),
        ("比转速 ns", num(metrics.get("specific_speed", float("nan")))),
        ("声功率级 Lw [dB]", num(metrics.get("sound_power_level", float("nan")))),
        ("1m 声压级 Lp [dBA]", num(metrics.get("sound_pressure_level_1m", float("nan")))),
        ("BPF [Hz]", num(metrics.get("bpf_hz", float("nan")))),
    ]
    geo_rows = [
        ("外径 D2 [m]", num(fan.outer_diameter, 5)),
        ("内径 D1 [m]", num(fan.inner_diameter, 5)),
        ("叶宽 b [m]", num(fan.blade_width, 5)),
        ("叶片数 Z", str(int(fan.blade_count))),
        ("进口角 β1 [°]", num(fan.inlet_angle)),
        ("出口角 β2 [°]", num(fan.outlet_angle)),
        ("扭转角 twist [°]", num(fan.twist_angle)),
        ("叶厚 t [m]", num(fan.blade_thickness, 5)),
        ("蜗壳间隙 δ [m]", num(fan.cut_off_gap, 5)),
    ]

    def build(rows):
        trs = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
        return f'<table>{trs}</table>'

    return (f'<h2>{viz._esc(title)}</h2>'
            f'<table><tr><th style="width:48%">性能指标</th><th>值</th>'
            f'<th style="width:30%">几何参数</th><th>值</th></tr>'
            + "".join(
                f'<tr><td>{pk}</td><td>{pv}</td><td>{gk}</td><td>{gv}</td></tr>'
                for (pk, pv), (gk, gv) in zip(perf_rows, geo_rows)
            )
            + "</table>")


# ---------------------------------------------------------------------------
# design 模式
# ---------------------------------------------------------------------------
def run_design(args) -> int:
    fan = make_fan(args)
    op = make_op(args)

    errs = fan.validate()
    if errs:
        for e in errs:
            print(f"[警告] {e}", file=sys.stderr)

    # —— 性能与声学评估（依赖 fan.aerodynamics / fan.acoustics）——
    summary: dict = {
        "mode": "design",
        "geometry": {
            "D2": fan.outer_diameter, "D1": fan.inner_diameter, "b": fan.blade_width,
            "Z": fan.blade_count, "beta1": fan.inlet_angle, "beta2": fan.outlet_angle,
            "thickness": fan.blade_thickness, "gap": fan.cut_off_gap,
            "curve_type": fan.curve_type, "twist_angle": fan.twist_angle,
        },
        "operating_point": {
            "Q": op.design_flow, "P": op.design_pressure,
            "rpm": op.rotational_speed, "noise_budget": op.max_sound_level,
        },
    }

    curve_cards: list = []
    try:
        from fan.performance import evaluate
        from fan import aerodynamics

        perf = evaluate(fan, op)
        summary["performance"] = {
            "flow_rate": perf.flow_rate,
            "total_pressure": perf.total_pressure,
            "static_pressure": perf.static_pressure,
            "shaft_power": perf.shaft_power,
            "efficiency": perf.efficiency,
            "specific_speed": perf.specific_speed,
            "sound_power_level": perf.sound_power_level,
            "sound_pressure_level_1m": perf.sound_pressure_level_1m,
            "bpf_hz": perf.bpf_hz,
        }
        summary["noise_budget_ok"] = bool(
            op.max_sound_level is None or perf.sound_pressure_level_1m <= op.max_sound_level
        )

        # 性能曲线 Q-Δp / Q-η / Q-P（fan.aerodynamics.perf_curve）
        flows = np.linspace(max(0.05 * op.design_flow, 1e-4), 1.5 * op.design_flow, 40)
        try:
            curve = aerodynamics.perf_curve(fan, op, flows)
            if isinstance(curve, dict):
                pressures = curve.get("static_pressure", curve.get("total_pressure"))
                total_pressures = curve.get("total_pressure")
                powers = curve.get("power", curve.get("shaft_power"))
                efficiencies = curve.get("efficiency")
            else:  # 兼容旧契约 (pressures, powers, efficiencies)
                pressures, powers, efficiencies = curve[:3]
                total_pressures = None
            flows = np.asarray(curve.get("flows", flows) if isinstance(curve, dict) else flows,
                               dtype=float).ravel()
            pressures = np.asarray(pressures, dtype=float).ravel()
            powers = np.asarray(powers, dtype=float).ravel()
            efficiencies = np.asarray(efficiencies, dtype=float).ravel()
            delta_series = [("静压 Δp [Pa]", pressures)]
            if total_pressures is not None:
                delta_series.append(("全压 Δp_t [Pa]", np.asarray(total_pressures, dtype=float).ravel()))
            curve_cards.append(viz.curve_svg(
                flows, delta_series, "流量 Q [m³/s]", "压力 Δp [Pa]", "性能曲线 Q-Δp"))
            curve_cards.append(viz.curve_svg(
                flows, [("效率 η", efficiencies)], "流量 Q [m³/s]", "效率 η [-]",
                "性能曲线 Q-η"))
            curve_cards.append(viz.curve_svg(
                flows, [("轴功率 P [W]", powers)], "流量 Q [m³/s]", "轴功率 P [W]",
                "性能曲线 Q-P"))
        except Exception as e:  # perf_curve 不可用时不阻断报告
            summary["perf_curve_error"] = str(e)
            print(f"[警告] 性能曲线生成失败：{e}", file=sys.stderr)
    except ImportError as e:
        summary["performance"] = {"status": "unavailable", "error": str(e)}
        print(f"[提示] 性能/声学模块未就绪，无法计算性能与噪音：{e}", file=sys.stderr)
    except Exception as e:
        summary["performance"] = {"status": "error", "error": str(e)}
        print(f"[错误] 性能评估失败：{e}", file=sys.stderr)

    # —— 3D 叶型导出 STEP/STL/CSV/OpenFOAM ——
    exported: dict = {}
    if args.export_step or args.export_stl or args.export_csv or args.export_openfoam:
        try:
            if args.export_step or args.export_stl:
                from fan.step_export import export_fan_step, export_fan_stl
                if args.export_step:
                    p_step = resolve_report(args.export_step)
                    export_fan_step(fan, p_step, n_span=3, n_points=13)
                    exported["step"] = p_step
                if args.export_stl:
                    p_stl = resolve_report(args.export_stl)
                    export_fan_stl(fan, p_stl, n_span=5, n_points=61)
                    exported["stl"] = p_stl
            if args.export_csv:
                from fan.step_export import export_csv
                p_csv = resolve_report(args.export_csv)
                export_csv(fan, p_csv)
                exported["csv"] = p_csv
            if args.export_openfoam:
                from fan.cfd_export import export_openfoam_case
                d_case = resolve_report(args.export_openfoam)
                export_openfoam_case(fan, d_case)
                exported["openfoam"] = d_case
        except Exception as e:
            exported["error"] = str(e)
            print(f"[错误] 导出失败：{e}", file=sys.stderr)
    summary["exported"] = exported

    # —— 组装报告 ——
    cards = [viz.blade_svg(fan)]
    if summary.get("performance", {}).get("status") not in ("unavailable", "error"):
        cards.append(_metric_table_html("设计点性能指标", fan, summary["performance"]))
    cards.extend(curve_cards)

    report = args.report or default_report("design")
    path = resolve_report(report)
    html_doc = viz.page_html(f"离心风扇设计报告 · {os.path.basename(path)}", *cards)
    _write(path, html_doc)

    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=True))
    print(f"\n[报告] {path}")
    if exported.get("step"):
        print(f"[导出 STEP] {exported['step']}")
    if exported.get("stl"):
        print(f"[导出 STL ] {exported['stl']}")
    if exported.get("csv"):
        print(f"[导出 CSV ] {exported['csv']}")
    if exported.get("openfoam"):
        print(f"[导出 OF  ] {exported['openfoam']}")
    return 0


# ---------------------------------------------------------------------------
# optimize 模式
# ---------------------------------------------------------------------------
def _extract_solutions(result) -> list:
    """提取最优解列表，每项为 (FanSpec, metrics dict)。"""
    if result is None:
        return []
    if isinstance(result, dict):
        sols = result.get("solutions") or result.get("population") or result.get("fans")
        return _extract_solutions(sols)
    if isinstance(result, (list, tuple)):
        out = []
        for item in result:
            fan, m = _fan_metrics_of(item)
            if fan is not None:
                out.append((fan, m))
        return out
    sols = getattr(result, "solutions", None) or getattr(result, "population", None) \
        or getattr(result, "fans", None)
    if sols is not None:
        return _extract_solutions(sols)
    return []


def _fan_metrics_of(item):
    """从单个解提取 (FanSpec, metrics)。"""
    fan = None
    metrics = {}
    if isinstance(item, dict):
        metrics = item.get("metrics", {}) or {}
        fan = item.get("fan")
        if fan is None:
            fan = item.get("spec") or item.get("fan_spec")
        if fan is None and any(k in item for k in ("outer_diameter", "D2")):
            fan = FanSpec(**{k: item[k] for k in
                             ("outer_diameter", "inner_diameter", "blade_width",
                              "blade_count", "inlet_angle", "outlet_angle",
                              "blade_thickness", "cut_off_gap") if k in item})
        if not metrics and fan is not None:
            metrics = {}
    else:
        fan = getattr(item, "fan", None) or getattr(item, "spec", None)
        metrics = getattr(item, "metrics", None) or {}
    return fan, metrics


def _run_optimization(fan0, op, problem, args):
    """调用优化引擎 fan.optimization.run_optimization。"""
    try:
        from fan.optimization import run_optimization
    except ImportError:
        raise ImportError("优化模块未就绪（缺少 fan.optimization.run_optimization）")

    return run_optimization(fan0, op, problem, pop_size=args.pop,
                            generations=args.gen, verbose=False)


def run_optimize(args) -> int:
    fan0 = make_fan(args)
    op = make_op(args)

    objectives = [
        Objective("flow_rate", maximize=True, label="风量最大化"),
        Objective("efficiency", maximize=True, label="效率最大化"),
    ]
    constraints = [
        Constraint("static_pressure", args.P, ">=", "静压≥设计值"),
        Constraint("sound_pressure_level_1m", args.noise_budget, "<=", "噪音≤预算"),
    ]
    problem = ProblemSpec(variables=DEFAULT_VARIABLES, objectives=objectives,
                          constraints=constraints)

    summary: dict = {
        "mode": "optimize",
        "operating_point": {
            "Q": op.design_flow, "P": op.design_pressure,
            "rpm": op.rotational_speed, "noise_budget": op.max_sound_level,
        },
        "pop": args.pop, "gen": args.gen,
    }

    try:
        result = _run_optimization(fan0, op, problem, args)
    except ImportError as e:
        print(f"[提示] {e}", file=sys.stderr)
        summary["status"] = "optimization_unavailable"
        summary["error"] = str(e)
        _write_optimize_report(args, summary, [])
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=True))
        print(f"\n[报告] {resolve_report(args.report or default_report('optimize'))}")
        return 2

    # 契约（fan.optimization.OptimizationResult）：
    #   result.objectives        (N, M) maximize 方向（越大越优），列=objectives 顺序
    #   result.pareto_indices    list[int]
    #   result.front_objectives() -> (M, K)  Pareto 前沿目标值矩阵
    #   result.rebuild_specs(base) -> list[FanSpec]
    # 目标 0 = flow_rate（delivered_capacity 给出的 Q*），目标 1 = efficiency。
    try:
        from fan.performance import delivered_capacity
    except ImportError:
        delivered_capacity = None

    if hasattr(result, "front_objectives") and hasattr(result, "rebuild_specs"):
        cv = np.asarray(result.cv, dtype=float) if hasattr(result, "cv") else None
        pidx = np.asarray(result.pareto_indices, dtype=int)
        front_obj = np.asarray(result.front_objectives(), dtype=float)  # (M, K)
        if cv is not None and cv.size and pidx.size:
            feas_mask = cv[pidx] <= 1e-6
        else:
            feas_mask = np.ones(pidx.size, dtype=bool)

        feas_front = front_obj[:, feas_mask] if front_obj.shape[1] else front_obj
        front_xy = feas_front[:2, :].T if (feas_front.shape[0] >= 2 and feas_front.shape[1]) \
            else np.empty((0, 2))

        specs = result.rebuild_specs(fan0)
        feasible_pidx = pidx[feas_mask] if pidx.size else np.asarray([], dtype=int)

        top_solutions = []
        if feas_front.shape[1] >= 1:
            # 帕累托前沿中按效率（第 1 目标）降序取前 3
            order3 = np.argsort(-feas_front[1, :])[:min(3, feas_front.shape[1])]
            for k in order3:
                gi = int(feasible_pidx[k])
                fan = specs[gi]
                metrics = {}
                if delivered_capacity is not None:
                    try:
                        _q, mm, _ok = delivered_capacity(fan, op)
                        if mm:
                            metrics = mm
                    except Exception:
                        metrics = {}
                if not metrics:
                    metrics = {
                        "flow_rate": float(feas_front[0, k]),
                        "efficiency": float(feas_front[1, k]),
                    }
                top_solutions.append((fan, metrics))
        n_solutions = int(feas_front.shape[1])
    else:
        # 兜底：旧版 / 非 OptimizationResult 返回结构
        front_solutions = _extract_solutions(result)
        front_xy = np.empty((0, 2))
        top_solutions = front_solutions[:3]
        n_solutions = len(front_solutions)

    summary["pareto_front_size"] = int(front_xy.shape[0])
    if front_xy.shape[0]:
        summary["pareto_front_min"] = {
            "flow_rate": float(np.nanmin(front_xy[:, 0])),
            "efficiency": float(np.nanmin(front_xy[:, 1])),
        }
        summary["pareto_front_max"] = {
            "flow_rate": float(np.nanmax(front_xy[:, 0])),
            "efficiency": float(np.nanmax(front_xy[:, 1])),
        }
    summary["n_solutions"] = n_solutions
    summary["top_solutions"] = [
        {
            "flow_rate": (fm[1].get("flow_rate") if isinstance(fm[1], dict) else None),
            "efficiency": (fm[1].get("efficiency") if isinstance(fm[1], dict) else None),
            "sound_pressure_level_1m":
                (fm[1].get("sound_pressure_level_1m") if isinstance(fm[1], dict) else None),
        }
        for fm in top_solutions
    ]

    _write_optimize_report(args, summary, top_solutions, front_xy)

    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=True))
    print(f"\n[报告] {resolve_report(args.report or default_report('optimize'))}")
    return 0


def _write_optimize_report(args, summary, top_solutions, front_xy=None) -> None:
    report = args.report or default_report("optimize")
    path = resolve_report(report)

    cards: list = []
    status = summary.get("status")
    if status == "optimization_unavailable":
        cards.append('<div class="card"><h2>优化结果</h2>'
                     '<p class="muted">优化模块未就绪，无法执行优化。'
                     '请确认 fan/optimization.py 已实现 run_optimization。</p></div>')
    else:
        # Pareto 前沿 SVG（风量 vs 效率，均为最大化）
        cards.append(viz.pareto_svg(
            front_xy if front_xy is not None else np.empty((0, 2)),
            "风量 Q [m³/s]", "全压效率 η [-]",
            maximize_x=True, maximize_y=True,
            title="Pareto 前沿（风量 vs 效率）"))
        # 前 3 最优方案：叶型 SVG + 指标表
        for i, (fan, metrics) in enumerate(top_solutions, 1):
            if fan is None:
                continue
            cards.append(viz.blade_svg(fan, title=f"最优方案 #{i} 叶型"))
            cards.append(_metric_table_html(f"最优方案 #{i} 指标", fan, metrics or {}))

    html_doc = viz.page_html(f"离心风扇优化报告 · {os.path.basename(path)}", *cards)
    _write(path, html_doc)


def _write(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = build_parser().parse_args(argv)
    if args.mode == "optimize":
        return run_optimize(args)
    return run_design(args)


if __name__ == "__main__":
    raise SystemExit(main())
