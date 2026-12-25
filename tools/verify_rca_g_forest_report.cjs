// Check report selectors, missing scores, links and layout without a server.
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL, fileURLToPath} = require('node:url');
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const folder = path.resolve(process.argv[2]);
(async()=>{
 const browser=await chromium.launch({executablePath:process.argv[3],headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:900},offline:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(!r.url().startsWith('file:')) errors.push(r.url())});
  await page.goto(pathToFileURL(path.join(folder,'index.html')).href);
  assert.deepEqual(errors,[]);
  assert.equal(await page.locator('#plot button').count(),36);
  assert.equal(await page.locator('#branches tbody tr').count(),6);
  assert.equal(await page.locator('#pred tbody tr').count(),8);
  const actual=JSON.parse(fs.readFileSync(path.join(folder,'summary.json'),'utf8'));
  for(let j=0;j<36;j++){
   await page.locator('#plot button').nth(j).evaluate(b=>b.click());
   assert.equal(await page.locator('#go').getAttribute('href'),'cine.html?step='+(j+1)+'&branch=M');
   const numbers=await page.locator('#pair tr.current td').allTextContents();
   assert.deepEqual(numbers.slice(1),actual.steps[j].px.tree.map(x=>x==null?'—':x.toFixed(2)));
   assert.doesNotMatch(await page.locator('#step').innerText(),/undefined|NaN|null/);
  }
  for(const href of await page.locator('a').evaluateAll(a=>a.map(b=>b.href))){
    const link=new URL(href);
    assert.ok(fs.existsSync(fileURLToPath(link)),href);
    if(link.hash)assert.equal(await page.locator(link.hash).count(),1);
  }
  await page.locator('#plot button').nth(14).click();
  if(process.argv.includes('--preview'))await page.screenshot({path:path.join(folder,'report-preview.png')});
  await page.evaluate(()=>document.querySelectorAll('details').forEach(el=>el.open=true));
  for(const width of [1440,1024,390]){
   await page.setViewportSize({width,height:860});
   assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
  }
  assert.deepEqual(errors,[]);
  console.log('Report passed. 36 selections, local links, 3 widths.');
 } finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
