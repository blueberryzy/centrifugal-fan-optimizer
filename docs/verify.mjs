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
check("predictAero.total_pressure", aero.total_pressure, 143.04, 1.0);
check("predictAero.efficiency", aero.efficiency, 0.4328, 1.0);

// ---------- (2) 声学：predictAcoustics ----------
// 注意：Python 声学模块自测用的参考绩效为 total_pressure=200 Pa（非 143.04），
// 这里对齐同一参考输入以得到 ≈57.18 dBA。
const ac = fc.predictAcoustics(fan, op, {
  flow_rate: 0.02, total_pressure: 200.0, static_pressure: 180.0,
  shaft_power: 6.0, efficiency: 0.65,
});
check("predictAcoustics.sound_pressure_level_1m", ac.sound_pressure_level_1m, 57.18, 1.0);
check("predictAcoustics.bpf_hz", ac.bpf_hz, 550.0, 1.0);

// ---------- (3) deliveredCapacity ----------
const [qStar, metrics, feasible] = fc.deliveredCapacity(fan, op); // max_sound_level=55
check("deliveredCapacity.Q*", qStar, 0.0437, 2.0);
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

// ---------- 附加信息：完整 evaluate() 交叉验证 ----------
const full = fc.evaluate(fan, op);
console.log(`\n[info] evaluate() 默认: total_pressure=${full.total_pressure.toFixed(2)} Pa, ` +
  `efficiency=${full.efficiency.toFixed(4)}, Lp(1m)=${full.sound_pressure_level_1m.toFixed(2)} dBA, ` +
  `BPF=${full.bpf_hz.toFixed(1)} Hz`);
console.log(`[info] 几何: chord=${fc.chordLength(fan).toFixed(4)} m, solidity=${fc.solidity(fan).toFixed(4)}`);

console.log(`\n结果: ${passed} PASS, ${failures} FAIL`);
if (failures > 0) process.exit(1);
process.exit(0);
