'use strict';

// Native 512 x 512 detector coordinates, including the original horizontal
// reflection in u. All world coordinates belong to the nominal camera model.
(() => {
  const pp = 255.5;
  const degrees = 180 / Math.PI;
  const add = (a, b) => a.map((x, i) => x + b[i]);
  const sub = (a, b) => a.map((x, i) => x - b[i]);
  const mul = (a, t) => a.map(x => x * t);
  const dot = (a, b) => a.reduce((n, x, i) => n + x * b[i], 0);
  const norm = a => Math.hypot(...a);
  const unit = a => mul(a, 1 / norm(a));
  const finite = (a, n) => Array.isArray(a) && a.length === n && a.every(Number.isFinite);

  function check(a, b, label) {
    const ok = Array.isArray(a)
      ? finite(a, a.length) && finite(b, a.length) && norm(sub(a, b)) < 1e-6
      : Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) < 1e-6;
    if (!ok) throw new Error('几何复核不符 · ' + label);
  }

  function ray(view, pixel) {
    if (!finite(pixel, 2)) throw new Error('无效的原图坐标');
    const [x, y] = pixel;
    return add(view.n, add(mul(view.u, (x - pp) / view.f[0]), mul(view.v, (y - pp) / view.f[1])));
  }

  function detector(view, pixel) {
    return add(view.source, mul(ray(view, pixel), view.sid));
  }

  function project(view, xyz) {
    if (!finite(xyz, 3)) throw new Error('无效的模型坐标');
    const d = sub(xyz, view.source);
    const z = dot(view.n, d);
    if (!(z > 1e-8)) throw new Error('投影点位于射线源后方');
    return [pp + view.f[0] * dot(view.u, d) / z, pp + view.f[1] * dot(view.v, d) / z];
  }

  function viewFrom(key, camera, targetKey) {
    const {series, frame, source, u, v, n, f, sid} = camera;
    if (![source, u, v, n].every(a => finite(a, 3)) || !finite(f, 2) ||
        f.some(x => x <= 0) || !Number.isFinite(sid) || sid <= norm(source) ||
        !Number.isInteger(series) || !Number.isInteger(frame) || frame < 1) {
      throw new Error('无效的相机参数');
    }
    // Invert the patient_x convention, n = (sin p, -cos p cos s, cos p sin s).
    const cs = Math.sign(u[0]) * Math.hypot(n[1], n[2]);
    const primary = Math.atan2(n[0], cs);
    const secondary = Math.abs(cs) > 1e-9
      ? Math.atan2(n[2] / cs, -n[1] / cs) : Math.atan2(-v[1], -v[2]);
    const angles = [primary * degrees, secondary * degrees];
    const cp = Math.cos(primary), sp = Math.sin(primary);
    const ct = Math.cos(secondary), st = Math.sin(secondary);
    check(u, [cp, sp * ct, -sp * st], 'u 方向');
    check(v, [0, -st, -ct], 'v 方向');
    check(n, [sp, -cp * ct, cp * st], '主射线方向');
    check(source, mul(n, -810), '共同等中心假设');

    const view = {
      key, series, frame, source: [...source], u: [...u], v: [...v], n: [...n],
      f: [...f], sid, angles, role: key === targetKey ? 'target' : 'input',
      center: add(source, mul(n, sid))
    };
    view.corners = [[-.5,-.5], [511.5,-.5], [511.5,511.5], [-.5,511.5]].map(p => detector(view, p));
    return view;
  }

  function reconstruct(views, observed, inputIndices) {
    const [a, b] = inputIndices.map(i => unit(ray(views[i], observed[i])));
    const [first, second] = inputIndices.map(i => views[i]);
    const d = sub(second.source, first.source);
    const cos = dot(a, b), det = 1 - cos * cos;
    if (det < 0.15 ** 2) throw new Error('输入射线夹角不足');
    const s = (dot(a, d) - cos * dot(b, d)) / det;
    const t = (cos * dot(a, d) - dot(b, d)) / det;
    const ends = [add(first.source, mul(a, s)), add(second.source, mul(b, t))];
    const xyz = mul(add(ends[0], ends[1]), .5);
    if (s <= 0 || t <= 0 || views.some(w => dot(sub(xyz, w.source), w.n) >= w.sid)) {
      throw new Error('分叉超出有效投影深度');
    }
    return {xyz, ends, gap: norm(sub(...ends)), angle: Math.acos(Math.abs(cos)) * degrees};
  }

  function build(g, cameraMap) {
    const views = Object.entries(cameraMap)
      .map(([key, c]) => viewFrom(key, c, g.target_key)).sort((a, b) => a.series - b.series);
    const target = views.findIndex(v => v.role === 'target');
    const inputs = views.map((_, i) => i).filter(i => i !== target);
    if (views.length !== 3 || target < 0 || new Set(views.map(v => v.series)).size !== 3 ||
        g.views.length !== 3 || !finite(g.shift_xy, 2) ||
        views[target].series !== g.target_series || views[target].frame !== g.target_frame ||
        inputs.map(i => 'S' + views[i].series).join(' + ') !== g.inputs) {
      throw new Error('三视角配对不符');
    }
    const clicks = views.map(view => {
      const mark = g.views.find(m => m.series === view.series);
      if (!mark || mark.frame !== view.frame) throw new Error('序列或帧号不符');
      return mark;
    });
    const points = ['p1', 'p2'].map(id => {
      const name = id.toUpperCase();
      const observed = clicks.map(m => {
        if (!finite(m[id], 2) || m[id].some(x => x < -.5 || x > 511.5)) {
          throw new Error('原图标注越界');
        }
        return m[id].slice();
      });
      const fit = reconstruct(views, observed, inputs);
      const impacts = views.map((v, i) => detector(v, observed[i]));
      const predicted = views.map(v => project(v, fit.xyz));
      const shifted = predicted.map((p, i) => i === target ? add(p, g.shift_xy) : p.slice());
      const error = sub(predicted[target], observed[target]);
      const after = sub(shifted[target], observed[target]);
      check(fit.gap, g[id].gap_mm, name + ' 射线间距');
      check(fit.angle, g[id].ray_angle_deg, name + ' 射线夹角');
      check(observed[target], g[id].observed, name + ' 人工点');
      check(predicted[target], g[id].predicted, name + ' 回投点');
      check(error, g[id + '_delta_xy'], name + ' 回投偏差');
      if (id === 'p1') {
        check(norm(error), g.before_px, 'P1 平移前');
        check(norm(after), g.after_px, 'P1 平移后');
        check(shifted[target], g.after_xy, 'P1 平移后回投点');
        check(after, g.after_delta_xy, 'P1 平移后偏差');
      } else {
        check(after, [0, 0], 'P2 投影平移量');
      }
      return {name, ...fit, observed, predicted, shifted, impacts};
    });
    return {views, points};
  }

  const api = {build, detector, project};
  if (typeof window !== 'undefined') window.CameraMath = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})();
