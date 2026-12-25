// Validate the local all-frame XA review, including the handoff to 3D.
// node tools/verify_rca_g_coupled_all.cjs <folder> <Edge executable>
const { chromium } = require('playwright'),
  path = require('node:path'),
  { pathToFileURL } = require('node:url'),
  assert = require('node:assert/strict');
(async () => {
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.argv[3],
    args: ['--disable-background-networking', '--disable-sync'],
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1400, height: 840 }, offline: true });
    p.setDefaultTimeout(5000);
    const errors = [];
    const url = pathToFileURL(path.resolve(process.argv[2], 'all.html')).href;
    p.on('pageerror', (e) => errors.push(e.message));
    p.on('console', (m) => {
      if (m.type() === 'error') errors.push(m.text());
    });
    p.on('request', (r) => {
      if (!/^(file:|blob:null\/)/.test(r.url())) errors.push('non-local browser request');
    });
    await p.goto(url);
    console.log(
      'payload',
      await p.evaluate(() => [
        d.path.length,
        d.joint.length,
        d.per_step?.length,
        d.anchor_agreement,
        $('modeName').textContent,
        $('quality').textContent,
        $('pairNum').textContent,
      ]),
    );
    await p.evaluate(
      async () =>
        await Promise.all(
          Object.values(images)
            .flat()
            .flatMap((r) => [r.image.decode(), r.mask.decode()]),
        ),
    );
    console.log('decoded 126 previews/masks');
    assert.equal(await p.locator('#cells rect').count(), 972);
    assert.equal(await p.locator('#clockPath').getAttribute('aria-pressed'), 'true');
    console.log('layout', await p.evaluate(() => [$('map').clientWidth, $('pair').clientWidth]));
    for (const [width, height] of [
      [1920, 1080],
      [1440, 900],
      [1366, 768],
      [1280, 720],
      [1100, 850],
      [960, 720],
      [830, 722],
      [700, 760],
      [450, 756],
      [375, 812],
      [320, 727],
    ]) {
      await p.setViewportSize({ width, height });
      const vals = await p.evaluate(() => [
        document.documentElement.clientWidth,
        document.documentElement.scrollWidth,
        document.documentElement.scrollHeight,
        Math.round(document.querySelector('.player').getBoundingClientRect().bottom),
        Math.round(document.querySelector('.port').getBoundingClientRect().width),
      ]);
      assert.equal(vals[0], vals[1]);
      console.log(width, height, vals);
    }
    await p.setViewportSize({ width: 1400, height: 840 });
    const test = await p.evaluate(() => {
      const seen = [new Set(), new Set()];
      function verify(model) {
        for (const v of [2, 3]) {
          const c = cards[v],
            r = row(v);
          const msg = JSON.stringify([index, v, c.index]);
          if (
            c.bar.value != index[v] ||
            c.index !== index[v] ||
            !c.xa.src.endsWith(r.image) ||
            !c.response.src.endsWith(r.mask)
          )
            throw Error('image ' + msg);
          if (c.d.getAttribute('d') !== line(d.shapes[model][v])) throw Error('model ' + msg);
          if (c.o.getAttribute('d') !== (r.ok ? line(r.obs) : '') || c.response.hidden !== r.ok)
            throw Error('line ' + msg);
          if (c.fit.textContent.includes('不评分') === r.ok) throw Error('score ' + msg);
          const val =
            walk && d.per_step?.length
              ? d.per_step[pathStep - 1].values[v - 2]
              : { px: r.bank_px[model], signal: r.bank_signal[model] };
          if (!c.signal.textContent.endsWith(fmt(val.signal, 3))) throw Error('signal ' + msg);
          if (r.ok && !c.fit.textContent.endsWith(fmt(val.px, 2) + ' px')) throw Error('px ' + msg);
        }
      }
      for (let k = 1; k <= d.path.length; k++) {
        seek(k);
        verify(d.joint[k - 1]);
        seen[0].add(index[2]);
        seen[1].add(index[3]);
        if (!here(...d.path[k - 1]) || !$('cine').href.endsWith('clip=4&frame=' + k))
          throw Error('step ' + k);
      }
      for (const v of sides) {
        $('clock' + v).click();
        for (let t = 1; t <= n[v]; t++) {
          seek(t);
          verify(row(v).model);
          if (
            index[v] !== t ||
            index[5 - v] !== row(v).matched ||
            !$('cine').href.endsWith('clip=' + v + '&frame=' + t)
          )
            throw Error('time');
        }
      }
      for (let i = 1; i <= 27; i++) {
        for (let j = 1; j <= 36; j++) {
          setPair(i, j, false);
          verify(d.choice[i - 1][j - 1]);
          if (!here(i, j) || $('score').textContent !== d.score[i - 1][j - 1].toFixed(3))
            throw Error('matrix');
          if ($('along').disabled !== !pathAt(i, j)) throw Error('offpath');
        }
      }
      $('clockPath').click();
      return seen.map((s) => s.size);
    });
    console.log('path coverage', test);
    assert.deepEqual(test, [27, 36]);
    await p.click('#start');
    await p.click('#play');
    await p.click('#next');
    assert.equal(await p.locator('#time').inputValue(), '2');
    await p.click('#prev');
    await p.click('#static');
    await p.click('#raw');
    assert.equal(await p.locator('.port svg').first().isVisible(), false);
    await p.click('#raw');
    assert.equal(await p.locator('.port svg').first().isVisible(), true);
    const box = await p.locator('#map').boundingBox();
    await p.mouse.click(box.x + (box.width * 387) / 404, box.y + (box.height * 26) / 303);
    assert.equal(await p.locator('#joint').getAttribute('aria-pressed'), 'true');
    assert.equal(await p.locator('#time2').inputValue(), '1');
    assert.equal(await p.locator('#time3').inputValue(), '36');
    await p.keyboard.press('ArrowDown');
    await p.keyboard.press('ArrowLeft');
    assert.equal(await p.locator('#time2').inputValue(), '2');
    assert.equal(await p.locator('#time3').inputValue(), '35');
    await p.click('#recommend');
    await p.click('#clockPath');
    await p.selectOption('#speed', '2');
    await p.click('#start');
    await p.waitForFunction(() => !playing && position() === duration(), null, { timeout: 12000 });
    assert.equal(await p.locator('#time2').inputValue(), '27');
    assert.equal(await p.locator('#time3').inputValue(), '36');
    for (const [mode, t] of [
      [4, 20],
      [2, 7],
      [3, 35],
    ]) {
      await p.goto(url);
      if (mode != 4) await p.click('#clock' + mode);
      const before = await p.evaluate((k) => {
        seek(k);
        return [index[2], index[3], cards[2].d.getAttribute('d'), cards[3].d.getAttribute('d')];
      }, t);
      await p.click('#cine');
      await p.locator('#stage[data-ready=true]').waitFor();
      const after = await p.evaluate(() => {
        const d = [2, 3].map((v) => document.querySelector('#s' + v));
        return [
          ...d.map((r) => Number(r.querySelector('.sample span').textContent.match(/[0-9.]+/)[0])),
          ...d.map((r) => r.querySelector('.projected').getAttribute('d')),
        ];
      });
      console.log(
        mode,
        t,
        before.slice(0, 2),
        after.slice(0, 2),
        before[2] === after[2],
        before[3] === after[3],
      );
      assert.deepEqual(before.slice(0, 2), after.slice(0, 2));
      for (const j of [2, 3]) {
        assert.ok(before[j] === after[j], 'Projected line changed on 3D handoff');
      }
    }
    assert.deepEqual(errors, []);
    console.log('All XA checks passed');
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
