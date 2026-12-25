const {chromium}=require('playwright'),assert=require('node:assert/strict'),{pathToFileURL}=require('node:url'),path=require('node:path');
(async()=>{const browser=await chromium.launch({headless:true,executablePath:process.argv[3],args:['--disable-background-networking','--disable-sync']});try{
const page=await browser.newPage({offline:true,viewport:{width:1400,height:840}});
const errors=[];page.setDefaultTimeout(8000);page.on('pageerror',e=>{errors.push(e.message);console.log('pageerror',e.message)});page.on('request',r=>{if(!r.url().startsWith('file:')&&!r.url().startsWith('about:')&&!r.url().startsWith('blob:'))errors.push('external')});
const dir=path.resolve(process.argv[2])+'/';
const goto=async (file)=>page.goto(pathToFileURL(path.resolve(dir,file)).href);
const check=async()=>{await page.evaluate(()=>Promise.all([...document.images].map(e=>e.decode())));assert.deepEqual(errors,[]);};

await goto('../rca_route_01/index.html');
await page.click('#dynamicG');
await page.locator('#stage[data-ready=true]').waitFor();
await page.click('#static');
await page.locator('#toMotion').click();
await page.locator('#stage[data-ready=true]').waitFor();
await page.click('#report');await check();
const refs=await page.locator('a[href]').evaluateAll(links=>links.map(a=>a.getAttribute('href')));
assert.ok(refs.length>=35);
for(const link of refs){
 const name=path.resolve(dir,link.split('#')[0]);
 assert.ok(require('node:fs').existsSync(name),name);
}
await page.screenshot({path:dir+'report_preview.png'});
for(const mode of ['#time','#other']){
 await page.locator(mode).click();
 const n=await page.locator('#pair option').count();
 assert.equal(n,mode=='#time'?2:4);
 for(let i=0;i<n;i++){
  await page.selectOption('#pair',{index:i});await check();
  assert.equal(await page.locator('#images polyline').count(),4)
 }
 for(const k of ['static','forks','obs','predicted'])await page.locator('[value="'+k+'"]').click();
 assert.equal(await page.locator('#images circle').count(),4);
 for(const k of ['static','forks','obs','predicted'])await page.locator('[value="'+k+'"]').click()
}
for(const [width,height] of [[1280,720],[1024,768],[820,1180],[560,810],[360,780],[320,640]]){
 await page.setViewportSize({width,height});
 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'overflow '+width)
}
await page.setViewportSize({width:1400,height:840});
for(const n of [1,0]){
 await page.locator('#candidates a').nth(n).click();
 const expected=n?2:21;
 await page.waitForFunction(x=>document.querySelector('#stage')?.dataset.frame===String(x),expected);await check();
 if(n===0){await page.waitForTimeout(400);await page.screenshot({path:dir+'preview.png'})}
 await page.click('#report');await check()
}
console.log("12 held images, 2 best positions, six viewports, no errors")
assert.deepEqual(errors,[]);}finally{await browser.close()}})().catch(e=>{console.error(e);process.exitCode=1})
