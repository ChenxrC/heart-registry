const {chromium}=require('playwright'),assert=require('node:assert/strict'),{pathToFileURL}=require('node:url'),path=require('node:path'),fs=require("node:fs");
(async()=>{const browser=await chromium.launch({headless:true,executablePath:process.argv[3],args:['--disable-background-networking','--disable-sync',...(process.argv.includes('--software')?['--disable-webgl']:[])]});try{
const page=await browser.newPage({offline:true,viewport:{width:1440,height:900}});
const errors=[];page.setDefaultTimeout(10000);page.on('pageerror',e=>{errors.push(e.message);console.log('pageerror',e.message)});page.on('request',r=>{if(!/^(file|about|blob):/.test(r.url()))errors.push('external')});
const root=path.resolve(process.argv[2]);
const go=async file=>page.goto(pathToFileURL(path.join(root,file)).href);
const snap=async file=>await page.screenshot({path:path.join(root,file)});
await go('index.html');await page.locator('body[data-ready="true"]').waitFor();
const check=async()=>assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'overflow');
const sizeGrid=[[1920,1080],[1440,900],[1366,768],[1280,720],[1024,768],[960,720],[820,1180],[390,844],[320,568]];
const method=async m=>page.click('button[data-m="'+m+'"]');
await snap('preview.png');
for (const [w,h] of sizeGrid){
 await page.setViewportSize({width:w,height:h});
 await check();
 if(w>=1024)assert.ok(await page.evaluate(()=>document.querySelector('.stats').getBoundingClientRect().bottom<innerHeight+1),'metrics below fold '+w)
}
await page.setViewportSize({width:1440,height:900});
const engine=await page.locator('#stage').getAttribute('data-engine');
if(process.argv.includes('--software'))assert.equal(engine,'canvas');
for(const k of ['cta','frame','fixed','joint']){
 await method(k);
 for(let j=0;j<3;j++) {
  await page.locator('button[data-v="'+j+'"]').click();
  const diff=page.locator('#diff');
  await diff.check();
  await page.click('#next');
  assert.ok(await page.evaluate(()=>new Set(document.querySelector('#predicted').getContext('2d').getImageData(0,0,96,96).data).size>15));
  await diff.uncheck()
 }
 assert.equal(await page.locator('#stage').getAttribute('data-method'),k)
}
await page.click('#truth');assert.equal(await page.locator('#truthText').isVisible(),false);
await page.click('#truth');await page.click('#reset');
await page.click('#hold');await page.click('#play');const v=await page.locator('#time').inputValue();
await page.waitForFunction(x=>document.getElementById('time').value!==x,v);await page.click('#play');
await page.click('nav a[href="#errors"]');
await page.waitForSelector('#errors:visible');
await page.evaluate(()=>window.scrollTo(0,0));
await page.screenshot({path:path.join(root,'metrics.png'),fullPage:true});
assert.equal(await page.locator('#perTime tr').count(),5);
for(const [w,h] of sizeGrid.slice(-3)){await page.setViewportSize({width:w,height:h}); await check()}
await page.click('button[data-seek="68"]');
assert.equal(await page.inputValue('#time'),'68');
await page.click('nav a[href="#design"]');await check();
await page.setViewportSize({width:1440,height:810});
await page.click('nav a[href="compare.html"]');await page.waitForSelector('body[data-ready=true]');
await snap('compare.png');
await page.click('#play');
await page.waitForFunction(()=>[...document.querySelectorAll('.stage')].every(e=>e.dataset.frame!=='8'));
await page.click('#play');
const vector=await page.locator('.stage').evaluateAll(a=>a.map(s=>s.dataset.frame));
assert.equal(vector.length,3);assert.equal(new Set(vector).size,1);
await check();
console.log(engine,'verified methods, playback, simultaneous phases and 9 layouts');
assert.deepEqual(errors,[]);}finally{await browser.close()}})().catch(e=>{console.error(e);process.exitCode=1})
