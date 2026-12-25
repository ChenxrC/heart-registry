'use strict';
// Verify the anonymous, self-contained report in an offline headless browser.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { createHash } = require('node:crypto');

async function verify(folder, exe) {
  const read = name => fs.readFileSync(path.resolve(folder, name));
  const check = JSON.parse(read('checkpoint.json'));
  for (const [name, expected] of Object.entries(check.outputs)) {
    assert.equal(createHash('sha256').update(read(name)).digest('hex'), expected);
  }
  const groups = JSON.parse(read('summary.json')).groups;
  const metrics = read('metrics.csv').toString().trim().split(/\r?\n/).slice(1);
  assert.equal(metrics.length, 12);
  const browser = await chromium.launch({
    executablePath: exe, headless: true, args: ['--disable-background-networking']
  });
  try {
    const p = await browser.newPage({ offline: true, acceptDownloads: false,
      viewport: { width: 1366, height: 900 } });
    const errors = [];
    p.on('pageerror', err => errors.push(err.message));
    p.on('request', req => { if (!req.url().startsWith('file:')) errors.push('nonlocal request'); });
    p.setDefaultTimeout(5000);
    await p.goto(pathToFileURL(path.resolve(folder, 'index.html')).href);
    for (const href of await p.locator('a').evaluateAll(links => links.map(a => a.getAttribute('href')))) {
      assert(fs.existsSync(path.resolve(folder, href)));
    }
    for (const [id, count] of Object.entries({rotation:6, all:6, plane:3, plane2:3, side:2, epiline:2})) {
      assert.equal(await p.locator('#' + id + ' tbody tr').count(), count);
    }
    assert.equal(await p.locator('#levels button').count(), 6);
    assert.equal(await p.locator('#labs button[aria-pressed=true]').getAttribute('data-l'), 'B');
    assert.equal(await p.locator('#levels button[aria-pressed=true]').textContent(), '25%');
    const boundary = await p.locator('#rotation tbody td:last-child').allTextContents();
    assert.deepEqual(boundary, ['未触边', '未触边', '未触边', '未触边', '原始触边', '两者触边']);
    const fields = ['held_bone_px','mean_px','p95_px','p1_px','p2_px'];
    for (const label of ['A', 'B']) {
      await p.locator('[data-l=' + label + ']').click();
      const rows = groups[label].dose;
      for (const [idx,row] of rows.entries()) {
        await p.locator('#levels button').nth(idx).click();
        const cells = await p.locator('#chart strong').allTextContents();
        assert.deepEqual(cells, fields.map(k => rows[0][k].toFixed(2) + ' → ' + row[k].toFixed(2)));
        const csv = metrics.map(s => s.split(',')).find(r => r[0] === label && +r[2] === row.strength);
        assert.deepEqual(csv.slice(3,8).map(Number), fields.map(k => row[k]));
        assert.equal(await p.locator('#levels button[aria-pressed=true]').textContent(), Math.round(row.strength*100)+'%');
      }
    }
    for (const block of await p.locator('details summary').all()) await block.click();
    assert(!/undefined|NaN|触边 未触边/.test(await p.locator('body').innerText()));
    for (const width of [1366, 375]) {
      await p.setViewportSize({width, height: 812});
      assert(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      assert(await p.evaluate(() => Array.from(document.querySelectorAll('.measure')).every(
        m => m.scrollWidth <= m.clientWidth)));
    }
    assert.deepEqual(errors, []);
    console.log('OK: report hashes and links, all 12 UI/CSV rows, 6 comparison tables, desktop and mobile');
  } finally {
    await browser.close();
  }
}
verify(process.argv[2], process.argv[3]).catch(err => {console.error(err);process.exitCode = 1;});
