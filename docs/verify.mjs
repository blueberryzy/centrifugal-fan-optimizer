// docs/verify.mjs —— 用 Node 真实运行 fan-core.js 并断言数值与 Python 版一致。
// 运行：node verify.mjs
import fc from "./fan-core.js";

let failures = 0;
let passed = 0;

function close(actual, expected, tolPct) {
  const rel = Math.abs(actual - expected) / Math.abs(expected);
  return rel <= (tolPct / 100.0);
}

function check(name, actual, expected, tolPct = 1.0) {
  const ok = close(actual, expected, tolPct);
  if (ok) {
    passed++;
    const rel = (Math.abs(actual - expected) / Math.abs(expected) * 100).toFixed(4);
    console.log(`PASS ${name}: actual=${actual}  expected≈${expected}  (rel=${rel}%)`);
  } else {
    failures++;
    const rel = (Math.abs(actual - expected) / Math.abs(expected) * 100).toFixed(4);
    console.error(`FAIL ${name}: actual=${actual}  expected≈${expected}  (rel=${rel}% > ${tolPct}%)`);
  }
}

// ---------- 默认几何与工况（与 Python 默认值一致） ----------
const fan = fc.defaultFan();
const op = fc.defaultOp(); // design_flow=0.02, design_pressure=80, rpm=3000, max_sound_level=55

// ---------- (1) 气动：predictAero ----------
const aero = fc.predictAero(fan, op); // flow=None -> op.design_flow
check("predictAero.total_pressure", aero.total_pressure, 217.2, 1.0);
check("predictAero.efficiency", aero.efficiency, 0.6572, 1.0);

// ---------- (2) 声学：predictAcoustics ----------
// 注意：Python 声学模块自测用的参考绩效为 total_pressure=200 Pa（非 143.04），
// 这里对齐同一参考输入以得到 ≈54.14 dBA（标准 A 计权）。
const ac = fc.predictAcoustics(fan, op, {
  flow_rate: 0.02, total_pressure: 200.0, static_pressure: 180.0,
  shaft_power: 6.0, efficiency: 0.65,
});
check("predictAcoustics.sound_pressure_level_1m", ac.sound_pressure_level_1m, 54.14, 1.0);
check("predictAcoustics.bpf_hz", ac.bpf_hz, 550.0, 1.0);

// ---------- (3) deliveredCapacity ----------
// op 默认 max_sound_level=65（与新全压匹配）
const [qStar, metrics, feasible] = fc.deliveredCapacity(fan, op);
check("deliveredCapacity.Q*", qStar, 0.0378, 2.0);
if (feasible && metrics) {
  passed++;
  console.log(`PASS deliveredCapacity.feasible: true (eff=${metrics.efficiency.toFixed(4)}, Lp=${metrics.sound_pressure_level_1m.toFixed(2)} dBA)`);
} else {
  failures++;
  console.error("FAIL deliveredCapacity.feasible: 期望 true");
}

// ---------- (4) NSGA2 toy 双目标 ----------
// 目标：x^2 与 (x-1)^2 的最大化方向（等价于 Python 自测 -x^2 / -(x-1)^2）
const toyProblem = {
  variables: [{ name: "x", low: 0, high: 1, vtype: "float" }],
  objectives: [
    { key: "o1", maximize: true, label: "x^2" },
    { key: "o2", maximize: true, label: "(x-1)^2" },
  ],
  constraints: [],
};
function toyEval(x) {
  const v = x[0];
  return [[v * v, (v - 1) * (v - 1)], 0.0];
}
const opt = new fc.NSGA2(toyProblem, 40, 0);
const res = opt.run(toyEval, 25);
if (res.pareto_indices.length > 0) {
  passed++;
  console.log(`PASS NSGA2.toy.pareto: ${res.pareto_indices.length} 个非支配解`);
} else {
  failures++;
  console.error("FAIL NSGA2.toy.pareto: Pareto 为空");
}

// ---------- (5) C 型 / S 型中弧线 ----------
const fanC = Object.assign({}, fc.defaultFan(), { curve_type: "c", outlet_angle: 135.0 });
if (fc.validateFan(fanC).length === 0) {
  passed++;
  console.log("PASS C型 validateFan: outlet=135° 合法");
} else {
  failures++;
  console.error("FAIL C型 validateFan: " + fc.validateFan(fanC).join("；"));
}
const betaC = fc.bladeAngleDistribution(fanC, 161).beta;
const betaCout = betaC[betaC.length - 1];
check("C型 出口 β2", betaCout, 135.0, 1.0);
if (betaCout > 100) {
  passed++;
  console.log(`PASS C型 出口 β>100: ${betaCout.toFixed(2)}°`);
} else {
  failures++;
  console.error(`FAIL C型 出口 β>100: ${betaCout.toFixed(2)}°`);
}

const fanS = Object.assign({}, fc.defaultFan(), { curve_type: "s", inlet_angle: 30.0, outlet_angle: 135.0 });
const betaS = fc.bladeAngleDistribution(fanS, 161).beta;
const minS = Math.min.apply(null, betaS);
const maxS = Math.max.apply(null, betaS);
if (minS <= 90 && 90 <= maxS) {
  passed++;
  console.log(`PASS S型 β 跨 90°: min=${minS.toFixed(2)}° max=${maxS.toFixed(2)}°`);
} else {
  failures++;
  console.error(`FAIL S型 β 跨 90°: min=${minS.toFixed(2)}° max=${maxS.toFixed(2)}°`);
}

// ---------- (6) 3D 展向扭转 ----------
const fanT = Object.assign({}, fc.defaultFan(), { twist_angle: 15.0 });
const b3d = fc.buildBlade3D(fanT, 5, 41);
const shapeOk = b3d.camber.length === 5 && b3d.camber[0].length === 41 && b3d.camber[0][0].length === 3;
if (shapeOk) {
  passed++;
  console.log("PASS buildBlade3D 形状: (5,41,3)");
} else {
  failures++;
  console.error(`FAIL buildBlade3D 形状: (${b3d.camber.length},${b3d.camber[0].length},${b3d.camber[0][0].length})`);
}
if (Math.abs(b3d.camber[0][0][2]) < 1e-9) {
  passed++;
  console.log("PASS buildBlade3D z 首层: ≈0");
} else {
  failures++;
  console.error(`FAIL buildBlade3D z 首层: ${b3d.camber[0][0][2]}`);
}
check("buildBlade3D z 末层", b3d.camber[4][0][2], fanT.blade_width, 1.0);
const midIdx = 20;
const dp = Math.hypot(
  b3d.pressure[2][midIdx][0] - b3d.suction[2][midIdx][0],
  b3d.pressure[2][midIdx][1] - b3d.suction[2][midIdx][1],
  b3d.pressure[2][midIdx][2] - b3d.suction[2][midIdx][2]
);
check("buildBlade3D |pressure-suction|", dp, fanT.blade_thickness, 1.0);

// ---------- (7) STEP 导出与校验 ----------
const stepText = fc.generateStep(fanT, b3d);
const stepVal = fc.validateStep(stepText);
if (stepVal.ok) {
  passed++;
  console.log("PASS generateStep.validateStep: ok");
} else {
  failures++;
  console.error("FAIL generateStep.validateStep: " + stepVal.errors.join("；"));
}
function countIn(text, needle) {
  return (text.match(new RegExp(needle, "g")) || []).length;
}
const facetBrep = countIn(stepText, "FACETED_BREP");
if (facetBrep >= 1) {
  passed++;
  console.log(`PASS STEP FACETED_BREP>=1: ${facetBrep}`);
} else {
  failures++;
  console.error(`FAIL STEP FACETED_BREP>=1: ${facetBrep}`);
}
const closedShell = countIn(stepText, "CLOSED_SHELL");
if (closedShell >= 1) {
  passed++;
  console.log(`PASS STEP CLOSED_SHELL>=1: ${closedShell}`);
} else {
  failures++;
  console.error(`FAIL STEP CLOSED_SHELL>=1: ${closedShell}`);
}
const advFace = countIn(stepText, "ADVANCED_FACE");
if (advFace > 0) {
  passed++;
  console.log(`PASS STEP ADVANCED_FACE>0: ${advFace}`);
} else {
  failures++;
  console.error(`FAIL STEP ADVANCED_FACE>0: ${advFace}`);
}

// ---------- (8) STL 导出 ----------
const stlText = fc.generateSTL(fanT, b3d, true);
const facetCount = countIn(stlText, "facet normal");
if (facetCount > 0) {
  passed++;
  console.log(`PASS generateSTL facet 数>0: ${facetCount} 个 facet`);
} else {
  failures++;
  console.error("FAIL generateSTL facet 数>0: 0 个 facet");
}

// ---------- 附加信息：完整 evaluate() 交叉验证 ----------
const full = fc.evaluate(fan, op);
console.log(`\n[info] evaluate() 默认: total_pressure=${full.total_pressure.toFixed(2)} Pa, ` +
  `efficiency=${full.efficiency.toFixed(4)}, Lp(1m)=${full.sound_pressure_level_1m.toFixed(2)} dBA, ` +
  `BPF=${full.bpf_hz.toFixed(1)} Hz`);
console.log(`[info] 几何: chord=${fc.chordLength(fan).toFixed(4)} m, solidity=${fc.solidity(fan).toFixed(4)}`);

console.log(`\n结果: ${passed} PASS, ${failures} FAIL`);
if (failures > 0) process.exit(1);
process.exit(0);
