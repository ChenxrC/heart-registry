'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const set = (id, text) => { $(id).textContent = text; };
  const px = n => n.toFixed(2) + ' px';
  const signed = n => (n > 0 ? '+' : '') + px(n);
  const range = ([a, b]) => a.toFixed(2) + ' 至 ' + px(b);
  const count = n => n.toLocaleString('zh-CN');
  const pictures = new Map();
  let active;

  // Both panels use identical source bounds, even when zooming in on P1.
  function bounds(g, zoom) {
    const size = zoom ? 136 : 388;
    const points = [g.p1.observed, g.p1.predicted, g.after_xy];
    const origin = [0, 1].map(axis => {
      const values = points.map(p => p[axis]);
      const middle = (Math.min(...values) + Math.max(...values)) / 2;
      return Math.max(61.5, Math.min(449.5 - size, middle - size / 2));
    });
    return {origin, size};
  }

  function drawPointPair(c, width, name, observed, predicted) {
    const [x, y] = observed;
    const [u, v] = predicted;
    const distance = Math.hypot(x - u, y - v);
    const close = distance < 13;
    const ring = close ? 8 : 6;
    const plus = close ? 4 : 5;
    function stroke(color, lineWidth) {
      c.strokeStyle = '#0a151f';
      c.lineWidth = lineWidth + 2;
      c.stroke();
      c.strokeStyle = color;
      c.lineWidth = lineWidth;
      c.stroke();
    }
    if (distance > ring + plus) {
      c.beginPath();
      c.moveTo(x, y);
      c.lineTo(u, v);
      stroke('#f6f9fc', 1.5);
    }
    c.beginPath();
    c.arc(x, y, ring, 0, Math.PI * 2);
    stroke('#69ffdb', 2.2);
    c.beginPath();
    c.moveTo(u - plus, v);
    c.lineTo(u + plus, v);
    c.moveTo(u, v - plus);
    c.lineTo(u, v + plus);
    stroke('#ffbf48', 2.4);

    const right = Math.max(x, u) + 13;
    const left = right + 34 < width ? right : Math.max(3, Math.min(x, u) - 45);
    const top = Math.min(width - 25, Math.max(3, (y + v) / 2 - 11));
    c.fillStyle = 'rgba(8,21,33,.85)';
    c.fillRect(left, top, 31, 22);
    c.fillStyle = '#f2f8ff';
    c.font = '600 13px "Segoe UI", sans-serif';
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    c.fillText(name, left + 15.5, top + 11);
  }

  function renderImages() {
    if (!active) return;
    const g = active;
    const zoom = $('zoom').checked;
    const plain = $('plain').checked;
    const {origin, size} = bounds(g, zoom);
    const [sx, sy] = origin.map(n => (n - 61.5) * 240 / 388);
    const side = size * 240 / 388;
    for (const after of [false, true]) {
      const canvas = $(after ? 'afterView' : 'beforeView');
      const width = canvas.getBoundingClientRect().width;
      if (!width) continue;
      const c = canvas.getContext('2d');
      const pos = p => p.map((n, j) => (n - origin[j]) * width / size);
      c.setTransform(canvas.width / width, 0, 0, canvas.height / width, 0, 0);
      c.drawImage(pictures.get(g.target_key), sx, sy, side, side, 0, 0, width, width);
      canvas.setAttribute('aria-label', g.label + ' 组 S' + g.target_series + ' 第 ' +
        g.target_frame + ' 帧，' + (zoom ? 'P1 局部放大' : '裁边预览') +
        (plain ? '，标记已隐藏' : after ? '，按 P2 平移后' : '，平移前'));
      if (plain) continue;
      drawPointPair(c, width, 'P1', pos(g.p1.observed), pos(after ? g.after_xy : g.p1.predicted));
      if (!zoom) {
        // P2 defines the shift, so its shifted cross is inside the manual ring.
        drawPointPair(c, width, 'P2', pos(g.p2.observed), pos(after ? g.p2.observed : g.p2.predicted));
      }
    }
  }

  function select(g) {
    active = g;
    for (const tab of $('tabs').children) {
      tab.setAttribute('aria-pressed', String(tab.value === g.label));
    }
    set('route', g.label + ' 组　' + g.inputs + ' 重建　→　S' + g.target_series +
      ' 第 ' + g.target_frame + ' 帧检验');
    set('before', px(g.before_px));
    set('after', px(g.after_px));
    const change = g.before_px - g.after_px;
    const word = change >= 0 ? '减少' : '增加';
    $('gain').classList.toggle('rise', change < 0);
    set('gain', word + ' ' + Math.abs(g.reduction_pct).toFixed(1) + '%');
    set('summary', px(g.before_px) + ' → ' + px(g.after_px) + '，' + word + ' ' + px(Math.abs(change)));
    set('dx', signed(g.shift_xy[0]));
    set('dy', signed(g.shift_xy[1]));
    const s = g.stress;
    set('afterRange', range(s.after_range_px));
    set('gainRange', range(s.gain_range_px));
    set('perturb', '六个点的每个坐标分别取预览图 −2、0、+2 px 偏移。' +
      count(s.count) + ' 种组合中有 ' + count(s.improved) + ' 种使 P1 偏差减小。范围只反映这组扰动。');
    set('actualLength', px(g.observed_length_px));
    set('predictedLength', px(g.predicted_length_px));
    set('angle', g.angle_abs_deg.toFixed(2) + '°');
    set('gap1', g.p1.gap_mm.toFixed(2) + ' 模型 mm');
    set('gap2', g.p2.gap_mm.toFixed(2) + ' 模型 mm');
    renderImages();
  }

  async function start() {
    const groups = window.DUAL.groups;
    for (const g of groups) {
      const source = window.AUDIT.images[g.target_key];
      if (!source) throw Error('Missing preview');
      const img = new Image();
      img.src = 'data:image/png;base64,' + source;
      await img.decode();
      if (img.width !== 240 || img.height !== 240) throw Error('Preview size mismatch');
      pictures.set(g.target_key, img);
      const tab = document.createElement('button');
      tab.type = 'button';
      tab.value = g.label;
      tab.textContent = g.label + ' 组 · S' + g.target_series;
      tab.addEventListener('click', () => select(g));
      $('tabs').append(tab);
    }
    $('loading').hidden = true;
    $('report').hidden = false;
    select(groups[0]);
    $('zoom').addEventListener('change', renderImages);
    $('plain').addEventListener('change', renderImages);
    window.addEventListener('resize', renderImages);
    document.body.dataset.ready = 'true';
  }
  start().catch(err => {
    $('report').hidden = true;
    $('loading').hidden = false;
    set('loading', '无法载入双分叉结果。请核对本目录的 result.js 和相邻 rca_landmark_02 目录中的 data.js。');
    console.error(err);
  });
})();
