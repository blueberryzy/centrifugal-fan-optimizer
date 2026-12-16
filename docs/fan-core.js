/* ============================================================================
 * fan-core.js —— 离心风扇叶型设计与优化：纯逻辑层（无 DOM）
 *
 * 由 Python 版 fan/ 包逐公式移植而来（core / geometry / aerodynamics /
 * acoustics / performance / optimization / viz）。单位与默认值完全一致（SI）。
 *
 * 加载方式（浏览器 + Node 双可用，UMD）：
 *   - 浏览器 <script src="fan-core.js"></script>：挂到全局 window.FanCore，
 *     并同时把各导出名直接挂到 window（方便直接调用）。
 *   - Node：module.exports 导出对象；ESM 中 `import fc from './fan-core.js'`
 *     即可取到同一对象。
 * ========================================================================== */
(function (root, factory) {
  "use strict";
  var api = factory();
  if (typeof module === "object" && module && typeof module.exports === "object") {
    module.exports = api;
  } else {
    root.FanCore = api;
    if (root) {
      for (var k in api) {
        if (Object.prototype.hasOwnProperty.call(api, k)) { root[k] = api[k]; }
      }
    }
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  /* ==========================================================================
   * 0. 基础工具与常量（core.py）
   * ========================================================================== */
  var RHO_AIR = 1.2;         // 空气密度 kg/m^3
  var MU_AIR = 1.81e-5;      // 动力粘度 Pa·s
  var C_SOUND = 343.0;       // 声速 m/s
  var P0_REF = 1.0e-12;      // 声功率参考
  var G = 9.80665;
  var DEG = Math.PI / 180.0;

  var CURVE_ARC = "arc";
  var CURVE_LOG_SPIRAL = "log_spiral";
  var CURVE_BEZIER = "bezier";

  function deg2rad(x) { return x * DEG; }
  function rad2deg(x) { return x / DEG; }

  function clamp(x, lo, hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
  }
  function finNum(x) {
    if (x == null) return 0.0;
    x = +x;
    return Number.isFinite(x) ? x : 0.0;
  }
  // Python 的 a % b（结果非负）
  function pymod(a, b) { var r = a % b; return r < 0 ? r + b : r; }
  function linspace(a, b, n) {
    var out = [];
    if (n <= 1) { out.push(a); return out; }
    for (var i = 0; i < n; i++) out.push(a + (b - a) * i / (n - 1));
    return out;
  }
  function interp1(x, xp, fp) {
    // np.interp 的一维线性插值（xp 升序，越界 clamp）
    if (x <= xp[0]) return fp[0];
    if (x >= xp[xp.length - 1]) return fp[fp.length - 1];
    for (var i = 0; i < xp.length - 1; i++) {
      if (x >= xp[i] && x <= xp[i + 1]) {
        var t = (x - xp[i]) / (xp[i + 1] - xp[i]);
        return fp[i] + t * (fp[i + 1] - fp[i]);
      }
    }
    return fp[fp.length - 1];
  }

  /* 可复现伪随机数（mulberry32，替代 np.random.default_rng(seed)） */
  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function makeRng(seed) {
    var rand = mulberry32(seed | 0);
    return {
      random: rand,
      integers: function (n) { return Math.floor(rand() * n); },
    };
  }

  function tipSpeed(fan, op) {
    return op.rotational_speed * Math.PI * fan.outer_diameter / 60.0;
  }
  function bladePassFrequency(fan, op) {
    return fan.blade_count * op.rotational_speed / 60.0;
  }

  /* ==========================================================================
   * 1. 数据模型（core.py 的 dataclass → 普通对象 + 工厂）
   * ========================================================================== */
  function defaultFan() {
    return {
      outer_diameter: 0.120,
      inner_diameter: 0.060,
      blade_width: 0.025,
      blade_count: 11,
      inlet_angle: 30.0,
      outlet_angle: 62.0,
      blade_thickness: 0.0012,
      curve_type: CURVE_ARC,
      volute_width: 0.032,
      cut_off_gap: 0.006,
    };
  }
  function defaultOp() {
    return {
      design_flow: 0.020,
      design_pressure: 80.0,
      rotational_speed: 3000.0,
      rho: RHO_AIR,
      mu: MU_AIR,
      max_sound_level: 55.0,
      min_efficiency: null,
    };
  }

  function validateFan(fan) {
    var errs = [];
    if (fan.outer_diameter <= fan.inner_diameter) errs.push("外径必须大于内径");
    if (fan.inner_diameter <= 0 || fan.outer_diameter <= 0) errs.push("内、外径必须为正");
    if (fan.blade_width <= 0) errs.push("叶宽必须为正");
    if (fan.blade_count < 3) errs.push("叶片数至少为 3");
    if (!(fan.inlet_angle > 0 && fan.inlet_angle < 90) ||
        !(fan.outlet_angle > 0 && fan.outlet_angle < 110)) errs.push("叶片安装角必须在合理范围");
    if (fan.blade_thickness <= 0) errs.push("叶片厚度必须为正");
    if ([CURVE_ARC, CURVE_LOG_SPIRAL, CURVE_BEZIER].indexOf(fan.curve_type) < 0) errs.push("未知叶型类型");
    return errs;
  }

  function fanToVector(fan, variables) {
    return variables.map(function (v) { return +fan[v.name]; });
  }
  function fanFromVector(x, variables, baseFan) {
    var out = Object.assign({}, baseFan);
    for (var i = 0; i < variables.length; i++) {
      var v = variables[i];
      var val = x[i];
      out[v.name] = v.vtype === "int" ? Math.round(val) : val;
    }
    return out;
  }

  var DEFAULT_VARIABLES = [
    { name: "outer_diameter", low: 0.08, high: 0.20, vtype: "float", unit: "m" },
    { name: "inner_diameter", low: 0.04, high: 0.14, vtype: "float", unit: "m" },
    { name: "blade_width", low: 0.015, high: 0.060, vtype: "float", unit: "m" },
    { name: "blade_count", low: 7, high: 17, vtype: "int", unit: "片" },
    { name: "inlet_angle", low: 10.0, high: 50.0, vtype: "float", unit: "°" },
    { name: "outlet_angle", low: 40.0, high: 90.0, vtype: "float", unit: "°" },
    { name: "blade_thickness", low: 0.0005, high: 0.003, vtype: "float", unit: "m" },
    { name: "cut_off_gap", low: 0.003, high: 0.015, vtype: "float", unit: "m" },
  ];
  var DEFAULT_OBJECTIVES = [
    { key: "flow_rate", maximize: true, label: "风量最大化" },
    { key: "efficiency", maximize: true, label: "效率最大化" },
  ];
  var DEFAULT_CONSTRAINTS = [
    { key: "static_pressure", threshold: 0.0, op: ">=", label: "静压≥设计值" },
    { key: "sound_pressure_level_1m", threshold: 1e9, op: "<=", label: "噪音≤预算" },
  ];

  function objectiveSens(o, value) { return o.maximize ? +value : -(+value); }
  function constraintViolation(c, value) {
    var v = +value;
    var ref = Math.max(Math.abs(c.threshold), 1e-9);
    if (c.op === ">=") return (c.threshold - v) / ref;
    if (c.op === "<=") return (v - c.threshold) / ref;
    if (c.op === "==") return Math.abs(v - c.threshold) / ref;
    return 0.0;
  }

  /* ==========================================================================
   * 2. 几何（geometry.py）
   * ========================================================================== */
  function _bladeAnglesDeg(pts, tangent) {
    var out = [];
    for (var i = 0; i < pts.length; i++) {
      var px = pts[i][0], py = pts[i][1];
      var r = Math.hypot(px, py);
      var erx = px / r, ery = py / r;
      var etx = -ery, ety = erx;          // e_theta = (-sinθ, cosθ)
      var tx = tangent[i][0], ty = tangent[i][1];
      var dr = tx * erx + ty * ery;
      var dt = tx * etx + ty * ety;
      out.push(rad2deg(Math.atan2(dr, dt)));
    }
    return out;
  }

  function _logSpiralCamber(r1, r2, b1, b2, n) {
    var betaM = 0.5 * (b1 + b2);
    var tanm = Math.tan(betaM);
    var theta2 = Math.log(r2 / r1) / tanm;
    var theta = linspace(0.0, theta2, n);
    var r = [], x = [], y = [];
    for (var i = 0; i < n; i++) {
      r.push(r1 * Math.exp(theta[i] * tanm));
      x.push(r[i] * Math.cos(theta[i]));
      y.push(r[i] * Math.sin(theta[i]));
    }
    var pts = [], tangent = [];
    for (var j = 0; j < n; j++) {
      pts.push([x[j], y[j]]);
      var dr = tanm * r[j];
      var tx = dr * Math.cos(theta[j]) - r[j] * Math.sin(theta[j]);
      var ty = dr * Math.sin(theta[j]) + r[j] * Math.cos(theta[j]);
      var tn = Math.hypot(tx, ty);
      tangent.push([tx / tn, ty / tn]);
    }
    var betaDeg = new Array(n).fill(rad2deg(betaM));
    return { pts: pts, betaDeg: betaDeg, tangent: tangent };
  }

  function _outletBladeAngle(px, py, cx, cy, psi1) {
    var psi = Math.atan2(py - cy, px - cx);
    var delta = pymod(psi - psi1, 2.0 * Math.PI);
    if (delta > Math.PI) delta -= 2.0 * Math.PI;
    var sgn = delta >= 0.0 ? 1.0 : -1.0;
    var tx = -sgn * Math.sin(psi);
    var ty = sgn * Math.cos(psi);
    var r = Math.hypot(px, py);
    var erx = px / r, ery = py / r;
    var etx = -py / r, ety = px / r;
    var beta = Math.atan2(tx * erx + ty * ery, tx * etx + ty * ety);
    var theta = Math.atan2(py, px);
    return [beta, theta];
  }

  function _arcCamber(r1, r2, b1, b2, n) {
    var denom = r2 * Math.cos(b2) - r1 * Math.cos(b1);
    if (Math.abs(denom) < 1e-14) return _logSpiralCamber(r1, r2, b1, b2, n);

    var rho = (r2 * r2 - r1 * r1) / (2.0 * denom);
    var rArc = Math.abs(rho);
    var cx = r1 - rho * Math.cos(b1);
    var cy = rho * Math.sin(b1);

    var psi1 = Math.atan2(0.0 - cy, r1 - cx);
    var d = Math.hypot(cx, cy);
    if (d < 1e-14) return _logSpiralCamber(r1, r2, b1, b2, n);

    var a = (r2 * r2 + d * d - rArc * rArc) / (2.0 * d);
    var h2 = r2 * r2 - a * a;
    if (h2 < 0.0) h2 = 0.0;
    var h = Math.sqrt(h2);
    var ux = cx / d, uy = cy / d;
    var mx = a * ux, my = a * uy;
    var pxx = -uy, pyy = ux;
    var cands = [[mx + h * pxx, my + h * pyy], [mx - h * pxx, my - h * pyy]];

    var best = null;
    for (var i = 0; i < cands.length; i++) {
      var qxp = cands[i][0], qyp = cands[i][1];
      var bc = _outletBladeAngle(qxp, qyp, cx, cy, psi1);
      var betaC = bc[0], thetaC = bc[1];
      var score = Math.abs(betaC - b2);
      var tie = thetaC >= 0.0 ? 0.0 : 1e-3;
      if (best === null || score < best[0] || (score === best[0] && tie < best[1])) {
        best = [score, tie, qxp, qyp];
      }
    }
    var p2x = best[2], p2y = best[3];

    var psi2 = Math.atan2(p2y - cy, p2x - cx);
    var dpsi = pymod(psi2 - psi1, 2.0 * Math.PI);
    if (dpsi > Math.PI) dpsi -= 2.0 * Math.PI;
    var psiEnd = psi1 + dpsi;
    var psi = linspace(psi1, psiEnd, n);

    var pts = [], tangent = [];
    var sgn = dpsi >= 0.0 ? 1.0 : -1.0;
    for (var k = 0; k < n; k++) {
      var xx = cx + rArc * Math.cos(psi[k]);
      var yy = cy + rArc * Math.sin(psi[k]);
      pts.push([xx, yy]);
      tangent.push([-sgn * Math.sin(psi[k]), sgn * Math.cos(psi[k])]);
    }
    var betaDeg = _bladeAnglesDeg(pts, tangent);
    return { pts: pts, betaDeg: betaDeg, tangent: tangent };
  }

  function _bezierCamber(r1, r2, b1, b2, n) {
    var betaM = 0.5 * (b1 + b2);
    var tanm = Math.tan(betaM);
    if (Math.abs(tanm) < 1e-12) return _logSpiralCamber(r1, r2, b1, b2, n);
    var theta2 = Math.log(r2 / r1) / tanm;

    var p0 = [r1, 0.0];
    var p3 = [r2 * Math.cos(theta2), r2 * Math.sin(theta2)];

    var phi1 = 0.0 + Math.PI / 2.0 - b1;
    var phi2 = theta2 + Math.PI / 2.0 - b2;
    var t0 = [Math.cos(phi1), Math.sin(phi1)];
    var t3 = [Math.cos(phi2), Math.sin(phi2)];

    var chord = Math.hypot(p3[0] - p0[0], p3[1] - p0[1]);
    var p1 = [p0[0] + (chord / 3.0) * t0[0], p0[1] + (chord / 3.0) * t0[1]];
    var p2 = [p3[0] - (chord / 3.0) * t3[0], p3[1] - (chord / 3.0) * t3[1]];

    var s = linspace(0.0, 1.0, n);
    var pts = [], tangent = [];
    for (var i = 0; i < n; i++) {
      var si = s[i], s2 = si * si, one = 1.0 - si, one2 = one * one;
      var x = (one2 * one) * p0[0] + 3.0 * one2 * si * p1[0] + 3.0 * one * s2 * p2[0] + s2 * si * p3[0];
      var y = (one2 * one) * p0[1] + 3.0 * one2 * si * p1[1] + 3.0 * one * s2 * p2[1] + s2 * si * p3[1];
      var dx = 3.0 * one2 * (p1[0] - p0[0]) + 6.0 * one * si * (p2[0] - p1[0]) + 3.0 * s2 * (p3[0] - p2[0]);
      var dy = 3.0 * one2 * (p1[1] - p0[1]) + 6.0 * one * si * (p2[1] - p1[1]) + 3.0 * s2 * (p3[1] - p2[1]);
      var tn = Math.hypot(dx, dy);
      pts.push([x, y]);
      tangent.push([dx / tn, dy / tn]);
    }
    var betaDeg = _bladeAnglesDeg(pts, tangent);
    return { pts: pts, betaDeg: betaDeg, tangent: tangent };
  }

  function _camberLine(fan, nPoints) {
    var n = Math.max(Math.floor(nPoints), 2);
    var r1 = fan.inner_diameter / 2.0;
    var r2 = fan.outer_diameter / 2.0;
    var b1 = deg2rad(fan.inlet_angle);
    var b2 = deg2rad(fan.outlet_angle);
    if (fan.curve_type === CURVE_ARC) return _arcCamber(r1, r2, b1, b2, n);
    if (fan.curve_type === CURVE_LOG_SPIRAL) return _logSpiralCamber(r1, r2, b1, b2, n);
    return _bezierCamber(r1, r2, b1, b2, n);
  }

  function buildBlade(fan, nPoints) {
    nPoints = nPoints || 161;
    var c = _camberLine(fan, nPoints);
    var pts = c.pts, tangent = c.tangent;
    var halfT = 0.5 * fan.blade_thickness;
    var suction = [], pressure = [];
    for (var i = 0; i < pts.length; i++) {
      // 法线 = 切线逆时针旋转 90°：n = (-ty, tx)
      var nx = -tangent[i][1], ny = tangent[i][0];
      suction.push([pts[i][0] - halfT * nx, pts[i][1] - halfT * ny]);
      pressure.push([pts[i][0] + halfT * nx, pts[i][1] + halfT * ny]);
    }
    var radius = pts.map(function (p) { return Math.hypot(p[0], p[1]); });
    return { points: pts, suction: suction, pressure: pressure, radius: radius };
  }

  function _rotatePts(pts, ang) {
    var c = Math.cos(ang), s = Math.sin(ang);
    return pts.map(function (p) { return [p[0] * c - p[1] * s, p[0] * s + p[1] * c]; });
  }

  function buildImpeller(fan, nPoints) {
    nPoints = nPoints || 161;
    var z = Math.floor(fan.blade_count);
    var base = buildBlade(fan, nPoints);
    var blades = [];
    for (var k = 0; k < z; k++) {
      var ang = 2.0 * Math.PI * k / z;
      blades.push({
        points: _rotatePts(base.points, ang),
        suction: _rotatePts(base.suction, ang),
        pressure: _rotatePts(base.pressure, ang),
      });
    }
    return blades;
  }

  function bladeAngleDistribution(fan, nPoints) {
    nPoints = nPoints || 161;
    var c = _camberLine(fan, nPoints);
    var r = c.pts.map(function (p) { return Math.hypot(p[0], p[1]); });
    return { radius: r, beta: c.betaDeg };
  }

  function _arcLength(pts) {
    var s = 0.0;
    for (var i = 1; i < pts.length; i++) {
      s += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    }
    return s;
  }

  function chordLength(fan) {
    var c = _camberLine(fan, 200);
    return _arcLength(c.pts);
  }

  function solidity(fan) {
    var r1 = fan.inner_diameter / 2.0;
    var r2 = fan.outer_diameter / 2.0;
    var rMid = 0.5 * (r1 + r2);
    return fan.blade_count * chordLength(fan) / (2.0 * Math.PI * rMid);
  }

  /* ==========================================================================
   * 3. 气动（aerodynamics.py）
   * ========================================================================== */
  var _ETA_MAX_LO = 0.60;
  var _ETA_MAX_HI = 0.72;
  var _PHI_D_LO = 0.15;
  var _PHI_D_HI = 0.30;
  var _W = 0.16;
  var _K_INC = 0.35;
  var _EPS = 1e-12;

  function _designPhi(beta2deg) {
    var phi = _PHI_D_LO + (_PHI_D_HI - _PHI_D_LO) * (beta2deg - 40.0) / 50.0;
    return clamp(phi, _PHI_D_LO, _PHI_D_HI);
  }
  function _etaMax(beta2deg) {
    var eta = _ETA_MAX_HI - (_ETA_MAX_HI - _ETA_MAX_LO) * (beta2deg - 40.0) / 50.0;
    return clamp(eta, _ETA_MAX_LO, _ETA_MAX_HI);
  }
  function _bladeCountFactor(Z) {
    if (Z <= 0) return 0.0;
    return clamp(0.82 + 0.18 * (Z / 12.0), 0.80, 1.0);
  }
  function _slipFactor(beta2rad, Z) {
    var sinB2 = Math.sin(beta2rad);
    if (sinB2 <= 0.0) return 1.0;
    if (Z <= 0) return 0.3;
    var wiesner = 1.0 - Math.sqrt(sinB2) / Math.pow(Z, 0.7);
    if (wiesner >= 0.3 && wiesner <= 0.95) return wiesner;
    var stodola = 1.0 - Math.PI * sinB2 / Z;
    return clamp(stodola, 0.3, 0.95);
  }

  function predictAero(fan, op, flow) {
    var Q = (flow === undefined || flow === null) ? op.design_flow : +flow;
    if (!Number.isFinite(Q)) Q = 0.0;
    if (Q < 0.0) Q = 0.0;

    var D2 = +fan.outer_diameter, D1 = +fan.inner_diameter, b = +fan.blade_width;
    var Z = Math.floor(fan.blade_count);
    var beta1 = +fan.inlet_angle, beta2 = +fan.outlet_angle;
    var n = +op.rotational_speed;
    var rho = (op.rho != null && op.rho > 0) ? +op.rho : 1.2;

    var perf = {
      flow_rate: finNum(Q), total_pressure: 0, static_pressure: 0, shaft_power: 0,
      hydraulic_power: 0, efficiency: 0, specific_speed: 0,
      sound_power_level: 0, sound_pressure_level_1m: 0, bpf_hz: 0, detail: {},
    };
    var detail = perf.detail;

    var u2 = Math.PI * D2 * n / 60.0;
    var u1 = Math.PI * D1 * n / 60.0;

    var area2 = Math.PI * D2 * b;
    var area1 = Math.PI * D1 * b;
    var c_m2 = area2 > _EPS ? Q / area2 : 0.0;
    var c_m1 = area1 > _EPS ? Q / area1 : 0.0;

    var beta2rad = deg2rad(beta2);
    var tanB2 = Math.tan(beta2rad);
    var cu2_inf = Math.abs(tanB2) < 1e-6 ? u2 : u2 - c_m2 / tanB2;

    var sigma = _slipFactor(beta2rad, Z);
    var cu2 = sigma * cu2_inf;
    var cu1 = 0.0;

    var dp_t_th = rho * (u2 * cu2 - u1 * cu1);
    if (dp_t_th < 0.0) dp_t_th = 0.0;

    var phi = u2 > _EPS ? c_m2 / u2 : 0.0;
    var phi_d = _designPhi(beta2);
    var eta_max = _etaMax(beta2);
    var fz = _bladeCountFactor(Z);

    var expArg = Math.pow((phi - phi_d) / _W, 2);
    var eta_gauss = expArg < 700.0 ? Math.exp(-expArg) : 0.0;

    var c_m1_d = (area1 > _EPS && op.design_flow > 0) ? op.design_flow / area1 : 0.0;
    var eta_inc;
    if (c_m1_d > _EPS) {
      var relInc = (c_m1 - c_m1_d) / c_m1_d;
      eta_inc = clamp(1.0 - _K_INC * relInc * relInc, 0.0, 1.0);
    } else {
      eta_inc = 1.0;
    }

    var eta_h = clamp(eta_max * eta_gauss * fz * eta_inc, 0.01, 0.95);

    var dp_t = dp_t_th * eta_h;
    var c_out = c_m2 * 1.2;
    var dp_dyn = 0.5 * rho * c_out * c_out;
    var dp_s = dp_t - dp_dyn;
    if (dp_s < 0.0) dp_s = 0.0;

    var p_hyd = dp_t * Q;
    var p_shaft = eta_h > _EPS ? p_hyd / eta_h : 0.0;

    var ns = (dp_t > _EPS && rho > _EPS) ? n * Math.sqrt(Q) / Math.pow(dp_t / rho, 0.75) : 0.0;

    perf.total_pressure = finNum(dp_t);
    perf.static_pressure = finNum(dp_s);
    perf.shaft_power = finNum(p_shaft);
    perf.hydraulic_power = finNum(p_hyd);
    perf.efficiency = finNum(eta_h);
    perf.specific_speed = finNum(ns);

    detail.u2 = finNum(u2);
    detail.u1 = finNum(u1);
    detail.c_m2 = finNum(c_m2);
    detail.c_m1 = finNum(c_m1);
    detail.cu2_inf = finNum(cu2_inf);
    detail.cu2 = finNum(cu2);
    detail.sigma = finNum(sigma);
    detail.dp_t_th = finNum(dp_t_th);
    detail.phi = finNum(phi);
    detail.phi_design = finNum(phi_d);
    detail.eta_max = finNum(eta_max);
    detail.w = _W;
    detail.eta_gauss = finNum(eta_gauss);
    detail.blade_count_factor = finNum(fz);
    detail.incidence_factor = finNum(eta_inc);
    detail.eta_h = finNum(eta_h);
    detail.c_out = finNum(c_out);
    detail.dynamic_head = finNum(dp_dyn);

    return perf;
  }

  function perfCurve(fan, op, flows) {
    var total = [], stat = [], power = [], eff = [];
    for (var i = 0; i < flows.length; i++) {
      var p = predictAero(fan, op, flows[i]);
      total.push(p.total_pressure);
      stat.push(p.static_pressure);
      power.push(p.shaft_power);
      eff.push(p.efficiency);
    }
    return {
      flows: flows,
      total_pressure: total,
      static_pressure: stat,
      power: power,
      efficiency: eff,
    };
  }

  /* ==========================================================================
   * 4. 声学（acoustics.py）
   * ========================================================================== */
  var KS_BASE = 40.0;
  var U2_REF = 40.0;
  var TONAL_REF = 2.0;
  var Z_REF = 7.0;
  var TONAL_Z_EXP = 1.5;
  var GAP_REF = 0.004;
  var TONAL_GAP_EXP = 0.8;

  var _A_FREQS = [31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0];
  var _A_DB = [-9.0, -7.0, -5.0, -2.5, 0.0, 2.0, 4.0, 1.0, -3.0, -7.0];
  var _A_FREQS_LOG = _A_FREQS.map(function (f) { return Math.log10(f); });

  var _Q_MIN = 1e-6;
  var _DP_MIN = 1e-3;
  var _GAP_MIN = 1e-4;
  var _BPF_MIN = 1.0;
  var _RATIO_MIN = 1e-6;

  function _aWeightCorrection(fHz) {
    var f = Math.max(+fHz, _BPF_MIN);
    return interp1(Math.log10(f), _A_FREQS_LOG, _A_DB);
  }
  function _energySum(levels) {
    var s = 0.0;
    for (var i = 0; i < levels.length; i++) s += Math.pow(10.0, levels[i] / 10.0);
    return 10.0 * Math.log10(s);
  }

  function predictAcoustics(fan, op, perf) {
    var q = Math.max(+perf.flow_rate, _Q_MIN);
    var dp_t = Math.max(+perf.total_pressure, _DP_MIN);
    var z = Math.max(+fan.blade_count, 1.0);
    var gap = Math.max(+fan.cut_off_gap, _GAP_MIN);

    var bpf = +bladePassFrequency(fan, op);
    var u2 = Math.max(+tipSpeed(fan, op), 1e-6);

    var ks_base = KS_BASE;
    var tip_corr = 20.0 * Math.log10(u2 / U2_REF);
    var ks_eff = ks_base + tip_corr;

    var broadband = ks_eff + 10.0 * Math.log10(q) + 20.0 * Math.log10(dp_t);

    var ratio = TONAL_REF * Math.pow(Z_REF / z, TONAL_Z_EXP) * Math.pow(GAP_REF / gap, TONAL_GAP_EXP);
    ratio = Math.max(ratio, _RATIO_MIN);
    var tonal = broadband + 10.0 * Math.log10(ratio);

    var lw = _energySum([broadband, tonal]);
    var tonal_inc = 10.0 * Math.log10(1.0 + ratio);

    var lw_to_lp = -10.0 * Math.log10(2.0 * Math.PI * 1.0 * 1.0);
    var a_corr = _aWeightCorrection(bpf);
    var lp_1m = lw + lw_to_lp + a_corr;

    var ks = lw - 10.0 * Math.log10(q) - 20.0 * Math.log10(dp_t);

    return {
      sound_power_level: lw,
      sound_pressure_level_1m: lp_1m,
      bpf_hz: bpf,
      tonal_dB: tonal,
      broadband_dB: broadband,
      specific_sound_level: ks,
      tip_speed: u2,
      ks_base: ks_base,
      tip_speed_correction_dB: tip_corr,
      tonal_increment_dB: tonal_inc,
      a_weight_correction_dB: a_corr,
    };
  }

  /* ==========================================================================
   * 5. 统一评估（performance.py）
   * ========================================================================== */
  function metricsFromPerf(perf) {
    return {
      flow_rate: +perf.flow_rate,
      total_pressure: +perf.total_pressure,
      static_pressure: +perf.static_pressure,
      shaft_power: +perf.shaft_power,
      efficiency: +perf.efficiency,
      specific_speed: +perf.specific_speed,
      sound_power_level: +perf.sound_power_level,
      sound_pressure_level_1m: +perf.sound_pressure_level_1m,
      bpf_hz: +perf.bpf_hz,
    };
  }

  function evaluate(fan, op, flow) {
    var perf = predictAero(fan, op, flow);
    var ac = predictAcoustics(fan, op, perf);
    perf.sound_power_level = +ac.sound_power_level;
    perf.sound_pressure_level_1m = +ac.sound_pressure_level_1m;
    perf.bpf_hz = +ac.bpf_hz;
    for (var k in ac) {
      if (typeof ac[k] === "number") perf.detail[k] = +ac[k];
    }
    return perf;
  }

  function evaluateWithMetrics(fan, op, flow) {
    var perf = evaluate(fan, op, flow);
    var m = metricsFromPerf(perf);
    m.valid = validateFan(fan).length === 0;
    return m;
  }

  function deliveredCapacity(fan, op, flowSpan, nScan) {
    flowSpan = flowSpan || [0.05, 3.0];
    nScan = nScan || 48;
    var q_nom = Math.max(+op.design_flow, 1e-6);
    var qs = linspace(flowSpan[0] * q_nom, flowSpan[1] * q_nom, nScan);
    var best_q = 0.0, best_m = null;
    for (var i = 0; i < qs.length; i++) {
      var q = qs[i];
      var m = evaluateWithMetrics(fan, op, q);
      if (m.static_pressure + 1e-6 < op.design_pressure) continue;
      if (op.max_sound_level != null && m.sound_pressure_level_1m > op.max_sound_level) continue;
      if (op.min_efficiency != null && m.efficiency < op.min_efficiency) continue;
      if (q > best_q) { best_q = q; best_m = m; }
    }
    if (best_m === null) return [0.0, null, false];
    return [best_q, best_m, true];
  }

  function violation(metrics, constraints) {
    var total = 0.0, satisfied = true;
    for (var i = 0; i < constraints.length; i++) {
      var c = constraints[i];
      var v = constraintViolation(c, metrics[c.key] != null ? metrics[c.key] : 0.0);
      if (v > 0) { satisfied = false; total += v; }
    }
    return [total, satisfied];
  }

  /* ==========================================================================
   * 6. 优化（optimization.py）
   * ========================================================================== */
  var _FEAS_TOL = 1e-6;

  function decodeVector(x, variables) {
    var lo = [], hi = [], y = [];
    for (var i = 0; i < variables.length; i++) {
      lo.push(variables[i].low);
      hi.push(variables[i].high);
      var yy = lo[i] + x[i] * (hi[i] - lo[i]);
      if (variables[i].vtype === "int") yy = Math.round(yy);
      y.push(clamp(yy, lo[i], hi[i]));
    }
    return y;
  }

  function sanitizeObjective(obj, n) {
    var arr = Array.prototype.slice.call(obj).map(function (v) { return +v; });
    if (arr.length < n) arr = arr.concat(new Array(n - arr.length).fill(-Infinity));
    else if (arr.length > n) arr = arr.slice(0, n);
    return arr.map(function (v) { return Number.isNaN(v) ? -Infinity : v; });
  }
  function sanitizeCv(cv) {
    var c = +cv;
    if (Number.isNaN(c)) return Infinity;
    return c >= 0.0 ? c : 0.0;
  }

  function dominates(a, b) {
    var gt = false;
    for (var i = 0; i < a.length; i++) {
      if (a[i] < b[i]) return false;
      if (a[i] > b[i]) gt = true;
    }
    return gt;
  }

  function nonDominatedSort(objectives) {
    var obj = objectives.map(function (r) { return r.slice(); });
    var n = obj.length;
    var fronts = [];
    if (n === 0) return fronts;
    var nDom = new Array(n).fill(0);
    var dominated = [];
    for (var i = 0; i < n; i++) dominated.push([]);
    for (var p = 0; p < n; p++) {
      for (var q = p + 1; q < n; q++) {
        if (dominates(obj[p], obj[q])) { dominated[p].push(q); nDom[q]++; }
        else if (dominates(obj[q], obj[p])) { dominated[q].push(p); nDom[p]++; }
      }
    }
    var current = [];
    for (var i2 = 0; i2 < n; i2++) if (nDom[i2] === 0) current.push(i2);
    while (current.length) {
      fronts.push(current.slice());
      var nxt = [];
      for (var i3 = 0; i3 < current.length; i3++) {
        var pp = current[i3];
        for (var j = 0; j < dominated[pp].length; j++) {
          var qq = dominated[pp][j];
          nDom[qq]--;
          if (nDom[qq] === 0) nxt.push(qq);
        }
      }
      current = nxt;
    }
    return fronts;
  }

  function crowdingDistance(objectives, fronts) {
    var obj = objectives;
    var n = obj.length, m = obj[0].length;
    var dist = new Array(n).fill(0.0);
    for (var fi = 0; fi < fronts.length; fi++) {
      var f = fronts[fi].slice();
      for (var j = 0; j < m; j++) {
        f.sort(function (a, b) { return obj[a][j] - obj[b][j]; });
        dist[f[0]] = Infinity;
        dist[f[f.length - 1]] = Infinity;
        var fmax = obj[f[f.length - 1]][j];
        var fmin = obj[f[0]][j];
        var span = fmax - fmin;
        if (span > 0.0 && f.length > 2) {
          for (var k = 1; k < f.length - 1; k++) {
            dist[f[k]] += (obj[f[k + 1]][j] - obj[f[k - 1]][j]) / span;
          }
        }
      }
    }
    return dist;
  }

  function NSGA2(problem, popSize, seed) {
    this.problem = problem;
    this.popSize = Math.floor(popSize == null ? 80 : popSize);
    if (this.popSize % 2 === 1) this.popSize += 1;
    if (this.popSize < 4) this.popSize = 4;
    this.seed = Math.floor(seed == null ? 0 : seed);
    this.rng = makeRng(this.seed);
    this.crossoverProb = 0.9;
    this.sbxEta = 20.0;
    this.mutEta = 20.0;
  }

  NSGA2.prototype._decode = function (x) {
    return decodeVector(x, this.problem.variables);
  };
  NSGA2.prototype._randArr = function (d) {
    var out = [];
    for (var i = 0; i < d; i++) out.push(this.rng.random());
    return out;
  };

  NSGA2.prototype._sbx = function (p1, p2) {
    var eta = this.sbxEta, d = p1.length;
    if (this.rng.random() < this.crossoverProb) {
      var c1 = [], c2 = [];
      for (var i = 0; i < d; i++) {
        var u = clamp(this.rng.random(), 1e-12, 1.0 - 1e-12);
        var beta;
        if (u <= 0.5) beta = Math.pow(2.0 * u, 1.0 / (eta + 1.0));
        else beta = Math.pow(1.0 / (2.0 * (1.0 - u)), 1.0 / (eta + 1.0));
        c1.push(clamp(0.5 * ((1.0 + beta) * p1[i] + (1.0 - beta) * p2[i]), 0.0, 1.0));
        c2.push(clamp(0.5 * ((1.0 - beta) * p1[i] + (1.0 + beta) * p2[i]), 0.0, 1.0));
      }
      return [c1, c2];
    }
    return [p1.slice(), p2.slice()];
  };

  NSGA2.prototype._mutate = function (x) {
    var eta = this.mutEta, d = x.length;
    var child = x.slice();
    var pm = 1.0 / d;
    for (var i = 0; i < d; i++) {
      if (this.rng.random() < pm) {
        var u = this.rng.random();
        var delta;
        if (u < 0.5) delta = Math.pow(2.0 * u, 1.0 / (eta + 1.0)) - 1.0;
        else delta = 1.0 - Math.pow(2.0 * (1.0 - u), 1.0 / (eta + 1.0));
        child[i] = x[i] + delta;
      }
    }
    return child.map(function (v) { return clamp(v, 0.0, 1.0); });
  };

  NSGA2.prototype._tournament = function (i1, i2, cv, ranks, crowd) {
    var fa = cv[i1] <= _FEAS_TOL, fb = cv[i2] <= _FEAS_TOL;
    if (fa !== fb) return fa ? i1 : i2;
    if (ranks[i1] !== ranks[i2]) return ranks[i1] < ranks[i2] ? i1 : i2;
    if (crowd[i1] !== crowd[i2]) return crowd[i1] > crowd[i2] ? i1 : i2;
    return this.rng.random() < 0.5 ? i1 : i2;
  };

  NSGA2.prototype._summary = function (gen, popObj, popCv) {
    var obj = popObj, cv = popCv;
    var feasible = cv.map(function (c) { return c <= _FEAS_TOL; });
    var anyF = feasible.some(function (b) { return b; });
    var best = [];
    for (var j = 0; j < obj[0].length; j++) {
      var mx = -Infinity;
      for (var i = 0; i < obj.length; i++) {
        if ((anyF ? feasible[i] : true) && obj[i][j] > mx) mx = obj[i][j];
      }
      best.push(mx);
    }
    return { generation: gen, best_objectives: best, feasible_count: feasible.filter(Boolean).length };
  };

  NSGA2.prototype.initState = function (evalFn) {
    var d = this.problem.variables.length;
    var nObj = this.problem.objectives.length;
    if (d === 0) throw new Error("problem 至少需要一个变量");
    if (nObj === 0) {
      var probe = evalFn(this._randArr(d));
      nObj = sanitizeObjective(probe[0], 0).length;
    }

    var cache = new Map();
    var allX = [], allObj = [], allCv = [];

    var self = this;
    function evaluateOne(x) {
      var key = x.map(function (v) { return Math.round(v * 1e12); }).join(",");
      if (cache.has(key)) return cache.get(key);
      var raw = evalFn(x);
      var obj = sanitizeObjective(raw[0], nObj);
      var cv = sanitizeCv(raw[1]);
      cache.set(key, [obj, cv]);
      allX.push(self._decode(x));
      allObj.push(obj);
      allCv.push(cv);
      return [obj, cv];
    }

    var pop = [];
    for (var i = 0; i < this.popSize; i++) pop.push(this._randArr(d));
    var popObj = [], popCv = [];
    for (var i2 = 0; i2 < pop.length; i2++) {
      var r = evaluateOne(pop[i2]);
      popObj.push(r[0]); popCv.push(r[1]);
    }
    var history = [this._summary(0, popObj, popCv)];
    return {
      gen: 0, pop: pop, popObj: popObj, popCv: popCv,
      history: history, cache: cache, allX: allX, allObj: allObj, allCv: allCv,
      nObj: nObj, d: d, evaluateOne: evaluateOne,
    };
  };

  NSGA2.prototype.evolve = function (state, ngens) {
    ngens = ngens == null ? 1 : ngens;
    var self = this;
    for (var g = 0; g < ngens; g++) {
      state.gen += 1;
      var pop = state.pop, popObj = state.popObj, popCv = state.popCv;
      var d = state.d;

      var fronts = nonDominatedSort(popObj);
      var ranks = new Array(pop.length).fill(-1);
      fronts.forEach(function (front, rank) { for (var i = 0; i < front.length; i++) ranks[front[i]] = rank; });
      var crowd = crowdingDistance(popObj, fronts);

      var offspring = [];
      for (var i = 0; i < pop.length; i += 2) {
        var p1 = this._tournament(this.rng.integers(pop.length), this.rng.integers(pop.length), popCv, ranks, crowd);
        var p2 = this._tournament(this.rng.integers(pop.length), this.rng.integers(pop.length), popCv, ranks, crowd);
        var cs = this._sbx(pop[p1], pop[p2]);
        offspring.push(this._mutate(cs[0]), this._mutate(cs[1]));
      }
      var offObj = [], offCv = [];
      for (var i2 = 0; i2 < offspring.length; i2++) {
        var rr = state.evaluateOne(offspring[i2]);
        offObj.push(rr[0]); offCv.push(rr[1]);
      }

      var merged = pop.concat(offspring);
      var mergedObj = popObj.concat(offObj);
      var mergedCv = popCv.concat(offCv);

      var mfronts = nonDominatedSort(mergedObj);
      var mranks = new Array(merged.length).fill(-1);
      mfronts.forEach(function (front, rank) { for (var i3 = 0; i3 < front.length; i3++) mranks[front[i3]] = rank; });
      var mcrowd = crowdingDistance(mergedObj, mfronts);

      var order = [];
      for (var i4 = 0; i4 < merged.length; i4++) order.push(i4);
      order.sort(function (a, b) {
        var fa = mergedCv[a] > _FEAS_TOL ? 1 : 0;
        var fb = mergedCv[b] > _FEAS_TOL ? 1 : 0;
        if (fa !== fb) return fa - fb;
        if (mranks[a] !== mranks[b]) return mranks[a] - mranks[b];
        return mcrowd[b] - mcrowd[a];
      });
      var selected = order.slice(0, this.popSize);

      state.pop = selected.map(function (i) { return merged[i]; });
      state.popObj = selected.map(function (i) { return mergedObj[i]; });
      state.popCv = selected.map(function (i) { return mergedCv[i]; });
      state.history.push(this._summary(state.gen, state.popObj, state.popCv));
    }
    return state;
  };

  NSGA2.prototype.finalize = function (state) {
    var AX = state.allX, AO = state.allObj, AC = state.allCv;
    var pareto = [];
    if (AO.length > 0) {
      var feasAll = AC.map(function (c) { return c <= _FEAS_TOL; });
      var anyF = feasAll.some(function (b) { return b; });
      var sIdx = [];
      for (var i = 0; i < feasAll.length; i++) if (anyF ? feasAll[i] : true) sIdx.push(i);
      var sub = sIdx.map(function (i) { return AO[i]; });
      var frontsAll = nonDominatedSort(sub);
      if (frontsAll.length) pareto = frontsAll[0].map(function (i) { return sIdx[i]; });
    }
    return {
      population_x: AX, objectives: AO, cv: AC, pareto_indices: pareto,
      history: state.history, problem: this.problem,
    };
  };

  NSGA2.prototype.run = function (evalFn, generations, callback) {
    generations = generations == null ? 80 : generations;
    var state = this.initState(evalFn);
    for (var g = 0; g < generations; g++) {
      this.evolve(state, 1);
      if (callback) callback(state.gen, state.pop, state.popObj, state.popCv);
    }
    return this.finalize(state);
  };

  /* ---- RBF 代理（optimization.py 的 RBFModel） ---- */
  function cdist(A, B) {
    var out = [];
    for (var i = 0; i < A.length; i++) {
      var row = [];
      for (var j = 0; j < B.length; j++) {
        var s = 0.0;
        for (var k = 0; k < A[i].length; k++) {
          var dd = A[i][k] - B[j][k]; s += dd * dd;
        }
        row.push(Math.sqrt(Math.max(s, 0.0)));
      }
      out.push(row);
    }
    return out;
  }

  function solveLinear(A, b) {
    // 高斯消元（部分主元），A n×n，b n×m -> X n×m
    var n = A.length;
    var M = [];
    for (var i = 0; i < n; i++) M.push(A[i].concat(b[i]));
    for (var col = 0; col < n; col++) {
      var piv = col;
      for (var r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
      if (Math.abs(M[piv][col]) < 1e-14) throw new Error("singular");
      var tmp = M[col]; M[col] = M[piv]; M[piv] = tmp;
      var pv = M[col][col];
      for (var j = col; j < M[col].length; j++) M[col][j] /= pv;
      for (var r2 = 0; r2 < n; r2++) {
        if (r2 === col) continue;
        var f = M[r2][col];
        for (var j2 = col; j2 < M[r2].length; j2++) M[r2][j2] -= f * M[col][j2];
      }
    }
    return M.map(function (row) { return row.slice(n); });
  }

  function RBFModel(regularization, maxCenters, seed) {
    this.regularization = regularization == null ? 1e-8 : +regularization;
    this.maxCenters = maxCenters == null ? 200 : Math.floor(maxCenters);
    this.seed = seed == null ? 0 : Math.floor(seed);
    this.rng = makeRng(this.seed);
    this.X_ = null; this.W_ = null; this.h_ = 1.0;
  }
  RBFModel.prototype._heuristicH = function (X) {
    var n = X.length;
    if (n < 2) return 1.0;
    var r = cdist(X, X);
    var vals = [];
    for (var i = 0; i < n; i++) for (var j = i + 1; j < n; j++) if (r[i][j] > 0.0) vals.push(r[i][j]);
    if (!vals.length) return 1.0;
    var h = vals.reduce(function (a, b) { return a + b; }, 0.0) / vals.length;
    return (Number.isFinite(h) && h > 0.0) ? h : 1.0;
  };
  RBFModel.prototype._kernel = function (r) {
    var self = this;
    return r.map(function (row) { return row.map(function (v) { return Math.exp(-Math.pow(v / self.h_, 2)); }); });
  };
  RBFModel.prototype.fit = function (X, Y) {
    X = X.slice().map(function (r) { return r.slice(); });
    Y = Y.slice().map(function (r) { return r.slice(); });
    if (X.length > this.maxCenters) {
      var idx = [];
      var n = X.length;
      var pool = [];
      for (var i = 0; i < n; i++) pool.push(i);
      // 简单抽样（可复现）
      for (var k = 0; k < this.maxCenters && pool.length; k++) {
        var j = this.rng.integers(pool.length);
        idx.push(pool[j]); pool.splice(j, 1);
      }
      var Xs = [], Ys = [];
      for (var i2 = 0; i2 < idx.length; i2++) { Xs.push(X[idx[i2]]); Ys.push(Y[idx[i2]]); }
      X = Xs; Y = Ys;
    }
    this.X_ = X;
    this.h_ = this._heuristicH(X);
    var n2 = X.length;
    var Phi = this._kernel(cdist(X, X));
    var tr = 0.0;
    for (var i3 = 0; i3 < n2; i3++) tr += Phi[i3][i3];
    var reg = Math.max(this.regularization, 1e-8 * tr / Math.max(n2, 1));
    var A = [];
    for (var i4 = 0; i4 < n2; i4++) {
      var row = Phi[i4].slice();
      row[i4] += reg;
      A.push(row);
    }
    try {
      this.W_ = solveLinear(A, Y);
    } catch (e) {
      // 奇异则加大正则重试
      var A2 = [];
      for (var i5 = 0; i5 < n2; i5++) {
        var row2 = Phi[i5].slice();
        row2[i5] += reg * 1000.0;
        A2.push(row2);
      }
      this.W_ = solveLinear(A2, Y);
    }
    return this;
  };
  RBFModel.prototype.predict = function (Xq) {
    if (this.X_ === null || this.W_ === null) throw new Error("RBFModel 尚未 fit");
    var K = this._kernel(cdist(Xq, this.X_));
    // K (p×n) @ W_ (n×m)
    var out = [];
    for (var i = 0; i < K.length; i++) {
      var row = [];
      for (var j = 0; j < this.W_[0].length; j++) {
        var s = 0.0;
        for (var k = 0; k < K[i].length; k++) s += K[i][k] * this.W_[k][j];
        row.push(s);
      }
      out.push(row);
    }
    return out;
  };

  /* ---- 便捷函数：真实物理评估接入 NSGA-II ---- */
  function runOptimization(baseFan, op, problem, options) {
    options = options || {};
    var popSize = options.pop_size == null ? 80 : options.pop_size;
    var generations = options.generations == null ? 80 : options.generations;
    var useSurrogate = !!options.use_surrogate;
    var seed = options.seed == null ? 0 : options.seed;
    var verbose = !!options.verbose;
    var progressCb = options.progress_cb || null;

    var variables = problem.variables;
    var nObj = problem.objectives.length;

    // 组装约束（覆盖占位阈值）
    var constraints = [];
    for (var i = 0; i < problem.constraints.length; i++) {
      var c = problem.constraints[i];
      var thresh = c.threshold;
      if (c.key === "static_pressure") thresh = op.design_pressure;
      else if (c.key === "sound_pressure_level_1m") {
        if (op.max_sound_level == null) continue;
        thresh = op.max_sound_level;
      }
      constraints.push({ key: c.key, threshold: thresh, op: c.op, label: c.label });
    }
    if (op.min_efficiency != null) {
      constraints.push({ key: "efficiency", threshold: op.min_efficiency, op: ">=", label: "效率≥最低效率" });
    }

    function trueEval(xNorm) {
      var x = decodeVector(xNorm, variables);
      var fan = fanFromVector(x, variables, baseFan);
      if (validateFan(fan).length > 0) return [new Array(nObj).fill(0), 10.0];
      var dc;
      try { dc = deliveredCapacity(fan, op); }
      catch (e) { return [new Array(nObj).fill(0), Infinity]; }
      var metrics = dc[1], feasible = dc[2];
      if (metrics == null || !feasible) return [new Array(nObj).fill(0), 10.0];
      var objectives = problem.objectives.map(function (o) {
        return objectiveSens(o, metrics[o.key] != null ? metrics[o.key] : 0.0);
      });
      var cv = violation(metrics, constraints)[0];
      return [objectives, cv];
    }

    var cache = new Map();
    function keyOf(x) { return x.map(function (v) { return Math.round(v * 1e12); }).join(","); }

    function evalFn(xNorm) {
      var key = keyOf(xNorm);
      if (cache.has(key)) return cache.get(key);
      var res = trueEval(xNorm);
      var obj = sanitizeObjective(res[0], nObj);
      var cv = sanitizeCv(res[1]);
      cache.set(key, [obj, cv]);
      return [obj, cv];
    }

    if (useSurrogate) {
      var rng2 = makeRng(seed + 1);
      var rbfObj = new RBFModel(1e-8, 200, seed + 1);
      var rbfCv = new RBFModel(1e-8, 200, seed + 2);
      var fittedN = 0;
      var trueEvalWrapped = trueEval;
      evalFn = function (xNorm) {
        var key = keyOf(xNorm);
        if (cache.has(key)) return cache.get(key);
        if (cache.size >= 30 && rng2.random() < 0.5) {
          var keys = Array.from(cache.keys());
          if (keys.length !== fittedN) {
            try {
              var Xs = keys.map(function (k) { return k.split(",").map(function (v) { return +v / 1e12; }); });
              var YsObj = keys.map(function (k) { return cache.get(k)[0]; });
              var YsCv = keys.map(function (k) { return [cache.get(k)[1]]; });
              rbfObj.fit(Xs, YsObj);
              rbfCv.fit(Xs, YsCv);
              fittedN = keys.length;
            } catch (e) { /* ignore */ }
          }
          if (fittedN === keys.length) {
            try {
              var predO = sanitizeObjective(rbfObj.predict([xNorm])[0], nObj);
              var predC = sanitizeCv(rbfCv.predict([xNorm])[0][0]);
              if (predO.every(function (v) { return Number.isFinite(v); }) && Number.isFinite(predC)) {
                cache.set(key, [predO, predC]);
                return [predO, predC];
              }
            } catch (e) { /* ignore */ }
          }
        }
        var res = trueEvalWrapped(xNorm);
        var obj = sanitizeObjective(res[0], nObj);
        var cv = sanitizeCv(res[1]);
        cache.set(key, [obj, cv]);
        return [obj, cv];
      };
    }

    var opt = new NSGA2(problem, popSize, seed);

    function progress(gen, popNorm, popObj, popCv) {
      var f = popCv.map(function (c) { return c <= _FEAS_TOL; });
      var feasibleCount = f.filter(Boolean).length;
      var bestF0 = null;
      for (var i = 0; i < f.length; i++) {
        if (f[i] && (bestF0 === null || popObj[i][0] > bestF0)) bestF0 = popObj[i][0];
      }
      if (progressCb) progressCb(gen, feasibleCount, bestF0);
      if (verbose && gen % 10 === 0) {
        console.log("[fan-opt] 代 " + gen + " | 可行 " + feasibleCount + "/" + popNorm.length + " | best_f0=" + bestF0);
      }
    }

    return opt.run(evalFn, generations, progress);
  }

  /* ==========================================================================
   * 7. SVG 可视化（viz.py，风格对齐）
   * ========================================================================== */
  var _BG = "#0f172a", _GRID = "#334155", _AXIS = "#475569", _TEXT = "#e2e8f0",
      _MUTED = "#94a3b8", _CYAN = "#22d3ee", _BLUE = "#60a5fa", _PINK = "#f472b6",
      _GREEN = "#4ade80", _AMBER = "#fbbf24", _RED = "#f87171", _VIOLET = "#c084fc",
      _STEEL = "#64748b", _SILVER = "#cbd5e1";
  var _CURVE_COLORS = [_CYAN, _PINK, _GREEN, _AMBER, _RED, _VIOLET, _BLUE];

  function _esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function _fmtNum(v) {
    if (!Number.isFinite(v)) return String(v);
    var s = v.toPrecision(6);
    return parseFloat(s).toString();
  }
  function _niceTicks(lo, hi, n) {
    if (!(Number.isFinite(lo) && Number.isFinite(hi)) || hi < lo) return [];
    if (hi === lo) return [lo];
    var span = hi - lo;
    var step0 = span / Math.max(n || 6, 1);
    var mag = Math.pow(10.0, Math.floor(Math.log10(step0)));
    var step = mag;
    [1.0, 2.0, 5.0, 10.0].forEach(function (m) {
      if (step0 <= m * mag && step === mag) step = m * mag;
    });
    var start = Math.ceil(lo / step) * step;
    var ticks = [], v = start;
    while (v <= hi + step * 1e-9) { ticks.push(v); v += step; }
    return ticks;
  }
  function _padRange(lo, hi, frac) {
    if (!(Number.isFinite(lo) && Number.isFinite(hi))) return [lo, hi];
    if (hi === lo) { var dd = Math.abs(hi) * 0.1 || 1.0; return [lo - dd, hi + dd]; }
    var d = (hi - lo) * (frac == null ? 0.08 : frac);
    if (d === 0) d = Math.abs(hi) * 0.1 || 1.0;
    return [lo - d, hi + d];
  }
  function _svgPolyline(pts, X, Y, color, width, dash) {
    if (!pts || pts.length < 2) return "";
    var coords = pts.map(function (p) { return X(p[0]).toFixed(2) + "," + Y(p[1]).toFixed(2); }).join(" ");
    var d = dash ? ' stroke-dasharray="' + dash + '"' : "";
    return '<polyline points="' + coords + '" fill="none" stroke="' + color + '" stroke-width="' + (width || 2.0) + '" stroke-linejoin="round" stroke-linecap="round"' + d + '/>';
  }
  function _svgPolygon(pts, X, Y, fill, fillOpacity, stroke, strokeWidth) {
    if (!pts || pts.length < 3) return "";
    var coords = pts.map(function (p) { return X(p[0]).toFixed(2) + "," + Y(p[1]).toFixed(2); }).join(" ");
    var s = stroke ? ' stroke="' + stroke + '" stroke-width="' + (strokeWidth || 1.0) + '"' : "";
    return '<polygon points="' + coords + '" fill="' + fill + '" fill-opacity="' + (fillOpacity == null ? 0.35 : fillOpacity) + '"' + s + '/>';
  }

  function bladeSvg(fan, blade, title) {
    title = title || "叶轮与叶片型线";
    var rInner = fan.inner_diameter / 2.0;
    var rOuter = fan.outer_diameter / 2.0;
    var rVolute = fan.outer_diameter / 2.0 + fan.cut_off_gap;
    var limit = rVolute > 0 ? rVolute * 1.18 : rOuter * 1.2;
    var cx = 280.0, cy = 326.0, scale = 252.0 / limit;
    function X(x) { return cx + x * scale; }
    function Y(y) { return cy - y * scale; }

    var parts = [];
    parts.push('<rect x="0" y="0" width="560" height="620" fill="' + _BG + '"/>');
    parts.push('<text x="280" y="30" fill="' + _TEXT + '" font-size="18" font-weight="600" text-anchor="middle">' + _esc(title) + '</text>');

    var blades = buildImpeller(fan);
    parts.push('<circle cx="' + cx.toFixed(2) + '" cy="' + cy.toFixed(2) + '" r="' + (rVolute * scale).toFixed(2) + '" fill="none" stroke="' + _AMBER + '" stroke-width="1.5" stroke-dasharray="6,4" stroke-opacity="0.85"/>');
    for (var i = 0; i < blades.length; i++) {
      var b = blades[i];
      if (b.suction && b.pressure) {
        var poly = b.suction.concat(b.pressure.slice().reverse(), [b.suction[0]]);
        parts.push(_svgPolygon(poly, X, Y, _BLUE, 0.28, _BLUE, 0.7));
      }
      if (b.points) parts.push(_svgPolyline(b.points, X, Y, _CYAN, 2.0));
    }
    parts.push('<circle cx="' + cx.toFixed(2) + '" cy="' + cy.toFixed(2) + '" r="' + (rOuter * scale).toFixed(2) + '" fill="none" stroke="' + _SILVER + '" stroke-width="2"/>');
    parts.push('<circle cx="' + cx.toFixed(2) + '" cy="' + cy.toFixed(2) + '" r="' + (rInner * scale).toFixed(2) + '" fill="none" stroke="' + _STEEL + '" stroke-width="1.5"/>');

    var ly = 84.0;
    function legendItem(color, label, shape) {
      var sw;
      if (shape === "fill") sw = '<rect x="400" y="' + (ly - 8) + '" width="18" height="10" fill="' + color + '" fill-opacity="0.5" stroke="' + color + '"/>';
      else if (shape === "dash") sw = '<line x1="400" y1="' + (ly - 4) + '" x2="418" y2="' + (ly - 4) + '" stroke="' + color + '" stroke-width="2" stroke-dasharray="5,4"/>';
      else sw = '<line x1="400" y1="' + (ly - 4) + '" x2="418" y2="' + (ly - 4) + '" stroke="' + color + '" stroke-width="3"/>';
      var txt = '<text x="426" y="' + ly + '" fill="' + _MUTED + '" font-size="12">' + _esc(label) + '</text>';
      ly += 22;
      return sw + txt;
    }
    parts.push(legendItem(_CYAN, "叶片中弧线", "line"));
    parts.push(legendItem(_BLUE, "吸力/压力面", "fill"));
    parts.push(legendItem(_SILVER, "外圆", "line"));
    parts.push(legendItem(_STEEL, "内圆", "line"));
    parts.push(legendItem(_AMBER, "蜗壳外沿", "dash"));

    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 620" role="img" aria-label="' + _esc(title) + '">' + parts.join("") + "</svg>";
  }

  function _cartesianHead(xlim, ylim, title, xLabel, yLabel, width, height) {
    width = width || 720; height = height || 460;
    var ml = 72, mr = 24, mt = 40, mb = 56;
    var plotW = width - ml - mr, plotH = height - mt - mb;
    function X(x) { return ml + (x - xlim[0]) / (xlim[1] - xlim[0]) * plotW; }
    function Y(y) { return mt + (1.0 - (y - ylim[0]) / (ylim[1] - ylim[0])) * plotH; }

    var parts = [];
    parts.push('<rect x="0" y="0" width="' + width + '" height="' + height + '" fill="' + _BG + '"/>');
    parts.push('<text x="' + (width / 2) + '" y="26" fill="' + _TEXT + '" font-size="17" font-weight="600" text-anchor="middle">' + _esc(title) + '</text>');
    _niceTicks(xlim[0], xlim[1], 6).forEach(function (t) {
      var px = X(t);
      parts.push('<line x1="' + px.toFixed(2) + '" y1="' + mt + '" x2="' + px.toFixed(2) + '" y2="' + (mt + plotH) + '" stroke="' + _GRID + '" stroke-width="1"/>');
      parts.push('<text x="' + px.toFixed(2) + '" y="' + (mt + plotH + 18) + '" fill="' + _MUTED + '" font-size="12" text-anchor="middle">' + _fmtNum(t) + '</text>');
    });
    _niceTicks(ylim[0], ylim[1], 6).forEach(function (t) {
      var py = Y(t);
      parts.push('<line x1="' + ml + '" y1="' + py.toFixed(2) + '" x2="' + (ml + plotW) + '" y2="' + py.toFixed(2) + '" stroke="' + _GRID + '" stroke-width="1"/>');
      parts.push('<text x="' + (ml - 8) + '" y="' + (py + 4).toFixed(2) + '" fill="' + _MUTED + '" font-size="12" text-anchor="end">' + _fmtNum(t) + '</text>');
    });
    parts.push('<rect x="' + ml + '" y="' + mt + '" width="' + plotW + '" height="' + plotH + '" fill="none" stroke="' + _AXIS + '" stroke-width="1"/>');
    parts.push('<text x="' + (ml + plotW / 2) + '" y="' + (height - 16) + '" fill="' + _TEXT + '" font-size="14" text-anchor="middle">' + _esc(xLabel) + '</text>');
    parts.push('<text x="16" y="' + (mt + plotH / 2) + '" fill="' + _TEXT + '" font-size="14" text-anchor="middle" transform="rotate(-90 16 ' + (mt + plotH / 2).toFixed(2) + ')">' + _esc(yLabel) + '</text>');
    return { parts: parts, X: X, Y: Y };
  }

  function _paretoFront2d(pts, maxX, maxY) {
    var s = pts.map(function (p) { return [maxX ? p[0] : -p[0], maxY ? p[1] : -p[1]]; });
    var keep = new Array(pts.length).fill(true);
    for (var i = 0; i < pts.length; i++) {
      for (var j = 0; j < pts.length; j++) {
        if (i === j) continue;
        var better = s[j][0] >= s[i][0] && s[j][1] >= s[i][1] &&
          (s[j][0] > s[i][0] || s[j][1] > s[i][1]);
        if (better) { keep[i] = false; break; }
      }
    }
    var front = [];
    for (var k = 0; k < pts.length; k++) if (keep[k]) front.push(pts[k]);
    front.sort(function (a, b) { return a[0] - b[0]; });
    return front;
  }

  function paretoSvg(points, xLabel, yLabel, maximizeX, maximizeY, title) {
    maximizeX = maximizeX == null ? true : maximizeX;
    maximizeY = maximizeY == null ? true : maximizeY;
    title = title || "Pareto 前沿";
    if (!points || !points.length) {
      return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 460"><rect width="720" height="460" fill="' + _BG + '"/><text x="360" y="230" fill="' + _MUTED + '" font-size="16" text-anchor="middle">无数据</text></svg>';
    }
    var xs = points.map(function (p) { return p[0]; });
    var ys = points.map(function (p) { return p[1]; });
    var xlim = _padRange(Math.min.apply(null, xs), Math.max.apply(null, xs), 0.08);
    var ylim = _padRange(Math.min.apply(null, ys), Math.max.apply(null, ys), 0.08);
    var h = _cartesianHead(xlim, ylim, title, xLabel, yLabel, 720, 460);
    var parts = h.parts, X = h.X, Y = h.Y;
    for (var i = 0; i < points.length; i++) {
      if (Number.isFinite(xs[i]) && Number.isFinite(ys[i])) {
        parts.push('<circle cx="' + X(xs[i]).toFixed(2) + '" cy="' + Y(ys[i]).toFixed(2) + '" r="2.6" fill="' + _MUTED + '" fill-opacity="0.55"/>');
      }
    }
    var front = _paretoFront2d(points, maximizeX, maximizeY);
    if (front.length >= 2) {
      parts.push(_svgPolyline(front, X, Y, _PINK, 3.0));
      for (var j = 0; j < front.length; j++) {
        parts.push('<circle cx="' + X(front[j][0]).toFixed(2) + '" cy="' + Y(front[j][1]).toFixed(2) + '" r="4.2" fill="' + _PINK + '" stroke="' + _BG + '" stroke-width="1.2"/>');
      }
    }
    parts.push('<line x1="540" y1="48" x2="558" y2="48" stroke="' + _PINK + '" stroke-width="3"/>');
    parts.push('<text x="564" y="52" fill="' + _MUTED + '" font-size="13">Pareto 前沿</text>');
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 460" role="img">' + parts.join("") + "</svg>";
  }

  function curveSvg(x, ys, xLabel, yLabel, title) {
    title = title || "曲线";
    if (!x || !x.length) {
      return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 460"><rect width="720" height="460" fill="' + _BG + '"/><text x="360" y="230" fill="' + _MUTED + '" font-size="16" text-anchor="middle">无数据</text></svg>';
    }
    var ymin = Infinity, ymax = -Infinity;
    for (var i = 0; i < ys.length; i++) {
      var arr = ys[i][1];
      for (var j = 0; j < arr.length; j++) {
        if (arr[j] < ymin) ymin = arr[j];
        if (arr[j] > ymax) ymax = arr[j];
      }
    }
    if (!Number.isFinite(ymin) || !Number.isFinite(ymax)) { ymin = 0; ymax = 1; }
    var xlim = _padRange(Math.min.apply(null, x), Math.max.apply(null, x), 0.04);
    var ylim = _padRange(ymin, ymax, 0.08);
    var h = _cartesianHead(xlim, ylim, title, xLabel, yLabel, 720, 460);
    var parts = h.parts, X = h.X, Y = h.Y;
    for (var i2 = 0; i2 < ys.length; i2++) {
      var label = ys[i2][0], arr2 = ys[i2][1];
      var color = _CURVE_COLORS[i2 % _CURVE_COLORS.length];
      var pts = [];
      for (var k = 0; k < x.length; k++) pts.push([x[k], arr2[k]]);
      parts.push(_svgPolyline(pts, X, Y, color, 2.2));
      parts.push('<line x1="540" y1="' + (48 + i2 * 20 - 4) + '" x2="558" y2="' + (48 + i2 * 20 - 4) + '" stroke="' + color + '" stroke-width="3"/>');
      parts.push('<text x="564" y="' + (48 + i2 * 20) + '" fill="' + _MUTED + '" font-size="13">' + _esc(label) + '</text>');
    }
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 460" role="img">' + parts.join("") + "</svg>";
  }

  function pageHtml(title) {
    var cards = [];
    for (var i = 1; i < arguments.length; i++) {
      var item = arguments[i];
      if (!item) continue;
      item = String(item).trim();
      if (item.indexOf("<svg") === 0) cards.push('<figure class="card">' + item + "</figure>");
      else cards.push('<div class="card">' + item + "</div>");
    }
    var body = cards.length ? cards.join("\n") : '<p class="muted">（无内容）</p>';
    return '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">' +
      '<meta name="viewport" content="width=device-width, initial-scale=1">' +
      '<title>' + _esc(title) + '</title><style>' +
      ':root{color-scheme:dark;--bg:#0b1220;--panel:#111827;--border:#1f2937;--text:#e2e8f0;--muted:#94a3b8}' +
      '*{box-sizing:border-box}body{margin:0;padding:24px;background:var(--bg);color:var(--text);font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",Roboto,sans-serif}' +
      '.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:20px}' +
      '.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px;overflow-x:auto}' +
      'figure.card{margin:0}svg{width:100%;height:auto;display:block}' +
      'table{border-collapse:collapse;width:100%;font-size:13px}th,td{border:1px solid var(--border);padding:6px 10px;text-align:left}th{color:var(--muted);background:#0f172a}' +
      '</style></head><body><header><h1>' + _esc(title) + '</h1></header><div class="cards">' + body + "</div></body></html>";
  }

  /* ==========================================================================
   * 导出
   * ========================================================================== */
  return {
    // 常量
    RHO_AIR: RHO_AIR, MU_AIR: MU_AIR, C_SOUND: C_SOUND, P0_REF: P0_REF, G: G, DEG: DEG,
    CURVE_ARC: CURVE_ARC, CURVE_LOG_SPIRAL: CURVE_LOG_SPIRAL, CURVE_BEZIER: CURVE_BEZIER,
    // 工具
    deg2rad: deg2rad, rad2deg: rad2deg, clamp: clamp,
    tipSpeed: tipSpeed, bladePassFrequency: bladePassFrequency,
    // 数据模型
    defaultFan: defaultFan, defaultOp: defaultOp,
    validateFan: validateFan, fanToVector: fanToVector, fanFromVector: fanFromVector,
    DEFAULT_VARIABLES: DEFAULT_VARIABLES, DEFAULT_OBJECTIVES: DEFAULT_OBJECTIVES, DEFAULT_CONSTRAINTS: DEFAULT_CONSTRAINTS,
    objectiveSens: objectiveSens, constraintViolation: constraintViolation,
    // 几何
    buildBlade: buildBlade, buildImpeller: buildImpeller,
    chordLength: chordLength, solidity: solidity, bladeAngleDistribution: bladeAngleDistribution,
    // 气动
    predictAero: predictAero, perfCurve: perfCurve,
    // 声学
    predictAcoustics: predictAcoustics,
    // 评估
    evaluate: evaluate, evaluateWithMetrics: evaluateWithMetrics, metricsFromPerf: metricsFromPerf,
    deliveredCapacity: deliveredCapacity, violation: violation,
    // 优化
    decodeVector: decodeVector, nonDominatedSort: nonDominatedSort, crowdingDistance: crowdingDistance,
    NSGA2: NSGA2, RBFModel: RBFModel, runOptimization: runOptimization,
    // 可视化
    bladeSvg: bladeSvg, paretoSvg: paretoSvg, curveSvg: curveSvg, pageHtml: pageHtml,
  };
});
