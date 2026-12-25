// Offline checks for a generated route and its local evidence pages.
// Optional --slide writes only the overview diagram, with no medical images.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

async function reports(page) {
  const items = await page.evaluate(() => steps.map(({key,url})=>({key,url})));
  assert.equal(items.length,14);
  assert.ok(await page.locator('a.node[href="#cta"]').evaluate(el=>{
    const box=s=>el.querySelector(s).getBoundingClientRect();
    return box('.name').right+4<box('.num').left && box('.caption').right+8<box('.surface').right;
  }), 'CTA label overlaps number or border');
  for (const [i,{key,url}] of items.entries()) {
    const selector = i<12 ? 'a.node' : i===12 ? 'a.score' : 'footer a';
    await page.locator(selector+'[href="#'+key+'"]').click();
    await page.waitForFunction(k=>current===k && document.getElementById('viewer').open,key);
    assert.equal(await page.locator('#ref').getAttribute('href'),url);
    if (i<12) assert.equal(await page.locator('a.jump').nth(i).getAttribute('href'),url);
    if (key==='cta') {
      assert.equal(url,'../rca_e_cine_61/index.html');
      const cine = page.frameLocator('#inside iframe');
      await cine.locator('#cine').waitFor();
      for (const phase of [67,74,81]) {
        await cine.locator('[data-phase="'+phase+'"]').click();
        assert.ok((await cine.locator('#sliceTitle').innerText()).startsWith(phase+'%'));
      }
      await cine.locator('#layerSlider').fill('60');
      assert.match(await cine.locator('#layerNumber').innerText(),/30/);
      await page.locator('#embed').click();
      assert.equal(await page.locator('#inside a.action').getAttribute('href'),'../rca_g_01/index.html#cta');
    }
    await page.evaluate(()=>Promise.all([...document.images].map(im=>im.decode())));
    assert.equal(await page.locator('#inside .gallery img').count(),await page.evaluate(k=>lookup[k].media.length,key));
    if (key==='trace') {
      const ecg = page.locator('#ecgPanel img');
      assert.ok(await ecg.isVisible());
      assert.ok(await ecg.evaluate(im=>im.src.startsWith('data:image/png;base64,') && im.naturalWidth>0));
      assert.match(await page.locator('.trace .field').textContent(),/0020,9241.*NominalPercentageOfCardiacPhase/);
      assert.ok(await page.locator('#ecgPanel .rr .ref b').isVisible());
      await page.locator('[aria-controls="traceComparison"]').click();
      assert.ok(await page.locator('#traceComparison').isVisible());
      assert.ok(await page.locator('#compareContext').isVisible());
      assert.match(await page.locator('#traceComparison').innerText(),/\d+\.\d+ px/);
      assert.ok(await ecg.isHidden());
      await page.locator('[aria-controls="ecgPanel"]').click();
      assert.ok(await ecg.isVisible());
    }
    await page.locator('#embed').click();
    const frame = await (await page.locator('#inside iframe').elementHandle()).contentFrame();
    await frame.waitForURL(new URL(url,page.url()).href);
    await frame.waitForLoadState('load');
    const ok = await frame.evaluate(()=>{
      const a = document.getElementById(location.hash.slice(1));
      return !!document.title && (!location.hash || !!(a && a.getClientRects().length))
        && !Array.from(document.images).some(im=>im.complete && !im.naturalWidth);
    });
    assert.ok(ok,key+' evidence not visible or image missing');
    await page.locator('#close').click();
    await page.locator('#viewer').waitFor({state:'hidden'});
  }
  console.log('Verified '+items.length+' sections and their evidence');
}

async function sceneTest(page) {
  for (const entry of ['#graph a.cardLink[href="#scene"]','#inside a.cardLink[href="#scene"]']) {
    if (entry.startsWith('#inside')) await page.locator('#boxes a.node[href="#geometry"]').click();
    await page.locator(entry).click();
    await page.waitForFunction(()=>current==='scene');
    await page.frameLocator('#inside iframe').locator('#scene').waitFor();
    await page.locator('#home').click();
    await page.locator('#viewer').waitFor({state:'hidden'});
  }
  await page.locator('#sceneBtn').click();
  const demo=page.frameLocator('#inside iframe');
  await demo.locator('#scene').waitFor();
  const residual=async i=>parseFloat(await demo.locator('#err'+i).innerText());
  for (const mode of [0,1,2]) {
    const option=demo.locator('#mode button').nth(mode);
    await option.click();
    assert.equal(await option.getAttribute('aria-pressed'),'true');
  }
  const observed=await residual(1);
  await demo.locator('#depth').fill('6');
  assert.equal(await residual(0),0);
  assert.notEqual(await residual(1),observed);
  await demo.locator('#swap').click();
  assert.equal(await residual(1),0);
  await demo.locator('#beat').click();
  assert.equal(await demo.locator('#beat').getAttribute('aria-pressed'),'true');
  await demo.locator('#reset').click();
  assert.equal(await demo.locator('#beat').getAttribute('aria-pressed'),'false');
  assert.equal(await demo.locator('#depth').inputValue(),'0');
  await page.locator('#home').click();
  await page.locator('#viewer').waitFor({state:'hidden'});
  console.log('3D controls and single-view depth ambiguity verified');
}

async function organControls(organs) {
  // The renderer updates data attributes on the next animation frame.
  const all='1,2,3,4,5,6,7,8';
  async function check(ids,focus=false,highlight=true,xray=true) {
    await organs.locator(`#stage[data-ready="true"][data-visible="${ids}"][data-focus-rca="${focus}"][data-highlight="${highlight}"][data-xray="${xray}"] canvas`).waitFor({timeout:15000});
    for (const [id,pressed] of Object.entries({focusRca:focus,highlightRca:highlight,xrayRca:xray})) {
      assert.equal(await organs.locator('#'+id).getAttribute('aria-pressed'),String(pressed),id);
    }
    assert.equal(await organs.locator('[data-toggle="8"]').getAttribute('aria-pressed'),String(ids.includes('8')));
  }
  await check(all);
  assert.equal(await organs.locator('#legend [data-toggle]').count(),8);
  await organs.locator('#focusRca').click();
  await check(all,true);
  await organs.locator('#highlightRca').click();
  await check(all,true,false);
  await organs.locator('#xrayRca').click();
  await check(all,true,false,false);
  assert.match(await organs.locator('#depthLabel').innerText(),/透视关闭/);
  await organs.locator('[data-toggle="8"]').click();
  await check('1,2,3,4,5,6,7',false,false,false);
  assert.match(await organs.locator('#depthLabel').innerText(),/右冠已隐藏/);
  await organs.locator('[data-toggle="8"]').click();
  await check(all,false,false,false);
  await organs.locator('#focusRca').click();
  await check(all,true,false,false);
  await organs.locator('#reset').click();
  await check(all);
  assert.match(await organs.locator('#depthLabel').innerText(),/透视开启/);
  await organs.locator('[data-solo="8"]').click();
  await check('8');
  assert.match(await organs.locator('#depthLabel').innerText(),/仅显示右冠主干/);
  await organs.locator('[data-solo="8"]').click();
  await check(all);
  await organs.locator('[data-group="chambers"]').click();
  await check('2,3,4,5',false,false,false);
  await organs.locator('[data-solo="6"]').click();
  await check('6',false,false,false);
  await organs.locator('#reset').click();
  await check(all);
}

async function vesselCheck(page) {
  const section=page.locator('#earlierScenes a.node');
  assert.deepEqual(await section.evaluateAll(links=>links.map(a=>a.getAttribute('href'))),['#organs','#vessel']);
  assert.deepEqual(await page.evaluate(()=>path.slice(-2)),['organs','vessel']);
  async function viewer(key) {
    await page.waitForFunction(k=>current===k && embedded,key);
    const link=key+'.html';
    assert.equal(await page.locator('#ref').getAttribute('href'),link);
    assert.equal(await page.locator('#earlierScenes a.node[href="#'+key+'"] + a.jump').getAttribute('href'),link);
    const frame=await (await page.locator('#inside iframe').elementHandle()).contentFrame();
    await frame.waitForURL(new URL(link,page.url()).href);
    return frame;
  }
  async function explanation(key) {
    await page.locator('#embed').click();
    assert.equal(await page.locator('.archiveChoice.selected').getAttribute('href'),'#'+key);
    assert.deepEqual(await page.locator('.archiveChoice').evaluateAll(links=>links.map(a=>a.getAttribute('href'))),['#organs','#vessel']);
    assert.match(await page.locator('#inside').innerText(),/G 组/);
  }
  await section.nth(0).click();
  const organs=await viewer('organs');
  await organControls(organs);
  await organs.locator('#toVessel').click();
  const frame=await viewer('vessel');
  assert.equal(await frame.locator('#phase').innerText(),'57%');
  const initialLength=await frame.locator('#length').innerText();
  assert.match(initialLength,/^\d+\.\d+ mm$/);
  const projection=await frame.locator('#projected2').getAttribute('src');
  await frame.getByRole('button',{name:'重追踪'}).click();
  await frame.locator('#curve').evaluate(im=>im.decode());
  assert.equal(await frame.locator('#curve').getAttribute('src'),'g57_retrace.png');
  assert.equal(await frame.locator('#phase').innerText(),'57%');
  const retracedLength=await frame.locator('#length').innerText();
  assert.match(retracedLength,/^\d+\.\d+ mm$/);
  assert.notEqual(retracedLength,initialLength);
  assert.equal(await frame.locator('#projected2').getAttribute('src'),projection);
  for(const phase of [45,69,57]){
    await frame.getByRole('button',{name:phase+'%'}).click();
    assert.match(await frame.locator('#curve').getAttribute('src'),new RegExp('curve_'+phase+'\\.png$'));
    assert.equal(await frame.locator('#projected2').getAttribute('src'),projection);
    await frame.locator('#curve').evaluate(im=>im.decode());
  }
  for(let i=0;i<4;i++){
    await frame.locator('#pairs button').nth(i).click();
    await frame.evaluate(()=>Promise.all([...document.images].map(im=>im.decode())));
    assert.equal(await frame.locator('#label2').innerText(),'第 '+(12+i)+' 帧');
    assert.equal(await frame.locator('#label3').innerText(),'第 '+(19+i)+' 帧');
    await frame.locator('[data-layer="raw"]').click();
    assert.ok(await frame.locator('#projected3').isHidden());
    await frame.locator('[data-layer="projected"]').click();
    assert.ok(await frame.locator('#projected2').isVisible());
    assert.ok(await frame.locator('#projected3').isVisible());
  }
  for(const [width,height] of [[1366,768],[1280,720],[1024,768],[360,780],[320,568]]){
    await page.setViewportSize({width,height});
    await frame.waitForFunction(w=>innerWidth<w && innerWidth>w*.88,width);
    const [x,y,w] = await frame.evaluate(()=>[document.documentElement.scrollWidth-innerWidth,
      document.documentElement.scrollHeight-innerHeight,document.getElementById('projected2').offsetWidth]);
    assert.ok(x<=1 && w>90 && (width<1024 || y<=2),'Vessel layout at '+width+' '+[x,y,w]);
  }
  await page.setViewportSize({width:1366,height:768});
  await frame.locator('#toOrgans').click();
  const returned=await viewer('organs');
  await returned.locator('#stage[data-ready="true"][data-visible="1,2,3,4,5,6,7,8"] canvas').waitFor({timeout:15000});
  await explanation('organs');
  await page.locator('#home').click();
  await page.locator('#viewer').waitFor({state:'hidden'});
  await section.nth(1).click();
  await (await viewer('vessel')).locator('#curve').waitFor();
  await explanation('vessel');
  await page.locator('#home').click();
  await page.locator('#viewer').waitFor({state:'hidden'});
  console.log('Verified G organ and RCA controls, two-way navigation, 3 CTA phases, 57% retrace and 4 XA pairs');
}

async function layouts(page) {
  const sizes = [[1366,768],[1920,1080],[1280,720],[1536,864],[1440,900],[1024,768],[820,1060],[768,900],[360,780],[320,568]];
  for (const [width,height] of sizes) {
    await page.setViewportSize({width,height});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.locator('#go').click();
    await page.waitForFunction(()=>current==='cta');
    const order = await page.evaluate(()=>path.slice());
    for (const k of order) {
      if (k==='trace') {
        await page.locator('#ecgPanel img').evaluate(im=>im.decode());
        const fits = await page.locator('.rr').evaluate(el=>{
          const labels=[...el.querySelectorAll('span:not(.ref)')].map(e=>{
            const range=document.createRange();
            range.selectNode(e.firstChild);
            return range.getBoundingClientRect();
          });
          return labels.every((box,i)=>!i || box.left>labels[i-1].right);
        });
        assert.ok(fits,'R-R phase labels overlap at '+width);
        await page.locator('[aria-controls="traceComparison"]').evaluate(b=>b.click());
        await page.evaluate(()=>Promise.all([...document.images].map(im=>im.decode())));
        const [dx,dy]=await page.evaluate(()=>[$('inside').scrollWidth-$('inside').clientWidth,$('inside').scrollHeight-$('inside').clientHeight]);
        assert.ok(dx<=1 && (width<1024 || dy<=2),'trace comparison overflow at '+width+' by '+[dx,dy]);
        await page.locator('[aria-controls="ecgPanel"]').evaluate(b=>b.click());
      }
      const [which,x,y] = await page.evaluate(()=>{
        const parent = $('viewer'), body = $('inside');
        return [current, Math.max(parent.scrollWidth-parent.clientWidth,body.scrollWidth-body.clientWidth),
                body.scrollHeight-body.clientHeight];
      });
      assert.equal(which,k);
      assert.ok(x<=1 && (width<1024 || y<=2), k+' overflow at '+width+' by '+[x,y]);
      if (k==='cta') {
        await page.frameLocator('#inside iframe').locator('#cine').waitFor();
        await page.locator('#embed').click();
        const overflow = await page.evaluate(()=>$('inside').scrollWidth-$('inside').clientWidth);
        assert.ok(overflow<=1,'CTA explanation overflow at '+width);
      }
      await page.locator('#next').evaluate(e=>e.click());
      await page.waitForFunction(key=>current!==key,k);
    }
    assert.equal(await page.locator('#viewer').isVisible(),false);
    if (width===360) {
      await page.locator('#mobile a[href="#scene"]').click();
      await page.waitForFunction(()=>current==='scene');
      await page.frameLocator('#inside iframe').locator('#scene').waitFor();
      await page.locator('#home').click();
      await page.locator('#viewer').waitFor({state:'hidden'});
    }
  }
  console.log('Verified presentation at '+sizes.length+' viewport sizes');
}

async function slide(page,folder) {
  await page.setViewportSize({width:1920,height:1080});
  await page.reload();
  await page.evaluate(()=>{
    document.querySelector('header .actions').remove();
    document.querySelector('.footerhint').textContent='主干对侧误差越低越好　·　分支对应仍待验证';
    document.querySelectorAll('.jump').forEach(e=>e.remove());
    document.querySelector('a.node[href="#cta"] .caption').textContent='G 组 45% · 57% · 69%';
    document.querySelectorAll('.cardLink text').forEach(e=>e.textContent=e.textContent.replace(' ↗',''));
    // The visible projection card references #projectionArt inside the symbol.
    if (!document.querySelector('#projectionArt')) throw Error('Missing projection diagram');
  });
  await page.addStyleTag({content:'main{width:96%;max-width:none;padding-top:14px}#graph{height:901px;max-height:none}footer{font-size:17px}.kicker{font-size:15px}'});
  assert.equal(await page.locator('img,iframe,dialog[open],image').count(),0);
  assert.ok(await page.evaluate(()=>document.documentElement.scrollHeight<=innerHeight));
  await page.screenshot({path:path.join(folder,'overview.png')});
  console.log('Exported overview.png');
}

(async()=>{
  const folder = path.resolve(process.argv[2]);
  const browser = await chromium.launch({headless:true,executablePath:process.argv[3],
    args:['--disable-background-networking','--disable-sync']});
  try {
    const page = await browser.newPage({offline:true,viewport:{width:1366,height:768}});
    const errors = [];
    page.setDefaultTimeout(5000);
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(!/^(file|about|data|blob):/.test(r.url())) errors.push('unexpected network request')});
    await page.goto(pathToFileURL(path.join(folder,'index.html')).href);
    await reports(page);
    await sceneTest(page);
    await vesselCheck(page);
    await layouts(page);
    if (process.argv.includes('--slide')) await slide(page,folder);
    assert.deepEqual(errors,[]);
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
