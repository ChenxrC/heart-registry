'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = require.resolve('../../web/rca_camera/geometry.js');
const math = require(source);

const close = (a, b) => assert.ok(Math.abs(a-b) < 1e-7, a + ' expected ' + b);
function same(a, b) {
  assert.equal(a.length, b.length);
  a.forEach((v, i) => close(v, b[i]));
}

// Symmetric 45-degree inputs. P1 rays have opposite out-of-plane slopes,
// so their closest points are separated. The P2 rays meet at z = 24.
function fixture() {
  const c = Math.SQRT1_2, t = 255.5, fx = 3550, fy = 4050;
  const q = 1 / 100, r = 24 / 810, y = t - fy*r;
  const angle = m => Math.acos(m*m/(1+m*m))*180/Math.PI;
  function camera(series, sin, cos) {
    return {series, frame: series + 10, source: [-810*sin, 810*cos, 0],
      u:[cos, sin, 0], v:[0, 0, -1], n:[sin, -cos, 0], f:[fx,fy], sid:1100};
  }
  const cameras = {third: camera(3,-c,c), first: camera(1,c,c), target: camera(2,0,1)};
  const g = {
    target_key:'target', target_series:2, target_frame:12, inputs:'S1 + S3',
    views:[
      {series:2, frame:12, p1:[t+3,t+4], p2:[t+15,y-1]},
      {series:3, frame:13, p1:[t,t-fy*q], p2:[t,y]},
      {series:1, frame:11, p1:[t,t+fy*q], p2:[t,y]}
    ],
    p1:{observed:[t+3,t+4], predicted:[t,t], ray_angle_deg:angle(q),
        gap_mm:1620*q/Math.sqrt(1+2*q*q)},
    p2:{observed:[t+15,y-1], predicted:[t,y], ray_angle_deg:angle(r), gap_mm:0},
    p1_delta_xy:[-3,-4], p2_delta_xy:[-15,1], shift_xy:[15,-1],
    after_xy:[t+15,t-1], after_delta_xy:[12,-5], before_px:5, after_px:13
  };
  return {g, cameras};
}

test('browser global, view order, native pixel edges and detector roundtrip', () => {
  const {g, cameras} = fixture();
  const ctx = {window:{}};
  vm.runInNewContext(fs.readFileSync(source, 'utf8'), ctx);
  const {views} = ctx.window.CameraMath.build(g, cameras);
  assert.equal(Array.from(views, v => v.key).join(), 'first,target,third');
  assert.equal(Array.from(views, v => v.role).join(), 'input,target,input');
  same(views.map(v => v.angles[0]), [45,0,-45]);
  same(views[1].center, [0,-290,0]);
  for (const view of views) {
    const px = [[-.5,-.5], [511.5,-.5], [511.5,511.5], [-.5,511.5]];
    view.corners.forEach((p,i) => same(math.project(view, p), px[i]));
    same(math.detector(view, [255.5,255.5]), view.center);
  }
  same(views[1].corners[0], [-256*1100/3550, -290, 256*1100/4050]);
  assert.throws(() => math.project(views[1], views[1].source));
});

test('skew ray midpoint, projection, native detector impacts and target-only shift', () => {
  const {g, cameras} = fixture();
  const snapshot = JSON.stringify([g, cameras]);
  const {views, points} = math.build(g, cameras);
  const [p1, p2] = points;
  same(p1.xyz, [0, (810-810/1.0002)*Math.SQRT1_2, 0]);
  same(p2.xyz, [0,0,24]);
  assert.ok(p1.ends[0][2] < 0 && p1.ends[1][2] > 0);
  close(p1.gap, g.p1.gap_mm);
  close(p2.gap, 0);
  for (const p of points) {
    views.forEach((v, i) => same(math.project(v, p.impacts[i]), p.observed[i]));
    for (const i of [0, 2]) {
      same(math.project(views[i], p.ends[i/2]), p.observed[i]);
      same(p.shifted[i], p.predicted[i]);
    }
  }
  same(p2.shifted[1], p2.observed[1]);
  same(p1.shifted[1], g.after_xy);
  assert.equal(JSON.stringify([g, cameras]), snapshot);
});

test('mismatched frames, mirrored basis, projections and residuals fail closed', () => {
  for (const change of [
    (g, cameras) => cameras.first.frame++,
    (g, cameras) => cameras.first.u[0] *= -1,
    g => g.target_series = 3,
    g => g.views[1].p1[0] += 5,
    g => g.views[0].p2[0] = NaN,
    g => g.p2.predicted[1]++,
    g => g.after_px--,
    g => g.p1.gap_mm++,
    g => g.shift_xy[0]++
  ]) {
    const {g, cameras} = fixture();
    change(g, cameras);
    assert.throws(() => math.build(g, cameras));
  }
});
