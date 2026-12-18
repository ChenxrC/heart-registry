// Browser checks use synthetic clicks only. No review file is retained.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
(async()=>{
 const [pack,browserPath]=process.argv.slice(2);
 const browser=await chromium.launch({headless:true,executablePath:browserPath});
 try{
  const page=await browser.newPage({viewport:{width:1380,height:950},acceptDownloads:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
  page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('unexpected request')});
  await page.goto(pathToFileURL(path.resolve(pack,'index.html')).href);
  const canvas=page.locator('article canvas');
  assert.equal(await canvas.count(),2);
  const check=page.locator('button[data-choice="same"]');
  assert(await check.isDisabled());assert(await page.isDisabled('#save'));
  for(const [i,label] of ['A22','B22','A23'].entries()){
   await page.locator('#tasks button').nth(i).click();
   await page.screenshot({path:path.join(pack,label+'.png'),fullPage:true});
  }
  await page.locator('#tasks button').first().click();
  await page.locator('.prev').first().click();
  await canvas.nth(0).click();
  assert(await page.isDisabled('#save'));await page.click('#reset');
  await page.click('#loop');await page.waitForFunction(()=>document.querySelector('#reset').disabled===false);
  await page.click('#reset');
  // Click synthetic offsets in the current crop. Derive native pixels from
  // the actual viewport so the check is independent of the study's hints.
  const pick=async(k,x,y)=>{
   const b=await canvas.nth(k).boundingBox();
   const {left,top,scale}=await page.evaluate(k=>transform(k),k);
   const native=[x-left/scale,y-top/scale].map(Math.round);
   const u=left+(native[0]+.5)*scale,v=top+(native[1]+.5)*scale;
   await page.mouse.click(b.x+b.width*u/1024,b.y+b.height*v/736);
   return native;
  };
  const a=await pick(0,80,90);assert(await check.isDisabled());
  const b=await pick(1,110,95);assert(await check.isEnabled());await check.click();
  await page.click('#direction');
  const c=await pick(0,120,115),d=await pick(1,130,110);
  assert.equal(await check.getAttribute('aria-pressed'),'false');
  await page.click('#zoom');await page.click('#root');await pick(0,260,220);
  await page.click('#undo');await check.click();
  await page.click('#next');await page.click('button[data-choice="obscured"]');
  await page.click('#next');await page.click('button[data-choice="uncertain"]');
  await page.fill('#note','browser test');
  const event=page.waitForEvent('download');
  await page.click('#save');const download=await event;
  const output=JSON.parse(fs.readFileSync(await download.path(),'utf8'));
  await download.delete();
  assert.equal(output.phase_confirmed,false);
  assert.deepEqual(output.records[0].views,[{root:a,direction:c},{root:b,direction:d}]);
  assert.deepEqual(output.records.map(r=>r.paired_root_confirmed),[true,false,false]);
  assert.equal(output.records[1].views[0].root,null);
  assert.equal(output.records[2].note,'browser test');
  await page.setViewportSize({width:390,height:840});
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);
  console.log('3 pairs, blank start, playback lock, correction, undo, native xy, optional direction, review states, offline export and narrow layout OK');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
