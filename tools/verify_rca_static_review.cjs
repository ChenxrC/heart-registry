'use strict';
// Offline UI checks with invented clicks. Intercept the download in memory.
// Neither review files, images, screenshots nor traces are written.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
const {pathToFileURL}=require('node:url');

async function verify(folder,exe){
 const browser=await chromium.launch({executablePath:exe,headless:true,args:['--disable-background-networking']});
 try {
  const p=await browser.newPage({offline:true,viewport:{width:1440,height:920},acceptDownloads:false});
  const errors=[];p.on('pageerror',err=>errors.push(err.name));
  await p.addInitScript(()=>{
   URL.createObjectURL=blob=>{window.exported=blob.text();return 'blob:offline'};
   URL.revokeObjectURL=()=>{};
   HTMLAnchorElement.prototype.click=function(){window.sent=this.download};
  });
  await p.goto(pathToFileURL(path.resolve(folder,'index.html')).href);
  p.setDefaultTimeout(5000);
  await p.waitForSelector('#workspace[data-ready=true]');
  const panel=i=>p.locator('canvas').nth(i);
  assert.equal(await p.locator('.panel').count(),3);
  const sizes=await p.evaluate(()=>[document.querySelector('canvas').clientWidth,document.querySelector('.decide').getBoundingClientRect().bottom]);
  console.log('Desktop panel width, decision row end',sizes);
  assert(sizes[0]>290);
  const click=async(i,x,y)=>panel(i).click({position:{x,y}});
  await click(0,130,90);
  await p.locator('#save').click();
  assert(await p.locator('dialog').isVisible());
  await p.locator('#back').click();
  assert.equal(await p.locator('#summary .draft').count(),1);
  await p.locator('#summary button').first().click();
  await click(0,180,110);
  for(const n of [1,2]){await click(n,165,165);await click(n,176,192)}
  await p.locator('[data-d="same"]').click();
  assert.equal(await p.locator('#status').getAttribute('data-ok'),'true');
  await p.locator('#clear').click();
  assert(await p.locator('[data-d="same"]').isDisabled());
  await p.locator('#undo').click();
  assert.equal(await p.locator('#status').getAttribute('data-ok'),'true');
  await p.locator('[data-tab="pair"]').click();
  assert.match(await p.locator('.panel').first().innerText(),/S2/);
  await p.locator('#enhance').click();
  await click(0,211,180);await click(1,218,182);
  await p.locator('[data-d="same"]').click();
  await p.locator('#next').click();
  await click(0,211,180);await click(1,218,182);
  assert(await p.locator('[data-d="same"]').isDisabled());
  await p.locator('[data-d="unclear"]').click();
  await p.locator('[data-tab="bone"]').click();
  for(let n=0;n<3;n++)await click(n,199,180);
  await p.locator('[data-d="same"]').click();
  await p.locator('[data-g="B"]').click();
  await p.locator('[data-d="unclear"]').click();
  await p.locator('#save').click();
  const text=await p.evaluate(()=>window.exported);
  const value=JSON.parse(text);
  assert.equal(value.groups.A.pair[1][0].decision,'same');
  assert.equal(value.groups.A.branches[0].decision,'same');
  assert.equal(value.groups.B.bone[0].decision,'unclear');
  assert.equal(await p.evaluate(()=>window.sent),'rca_static_review.json');
  assert(!text.includes('base64')&&!text.includes('camera'));
  await p.reload();
  await p.waitForSelector('#workspace[data-ready=true]');
  await p.setInputFiles('#file',{name:'mock.json',mimeType:'application/json',buffer:Buffer.from(text)});
  await p.waitForSelector('#summary:not([hidden])');
  await p.locator('#save').click();
  assert.deepEqual(JSON.parse(await p.evaluate(()=>window.exported)),value);
  await p.locator('[data-tab="pair"]').click();
  for(const g of ['A','B']){
   await p.locator('[data-g="'+g+'"]').click();
   for(let s=0;s<3;s++){
    await p.locator('#series button').nth(s).click();
    await p.waitForFunction(()=>Array.from(document.querySelectorAll('canvas')).every(c=>{
     const buf=c.getContext('2d').getImageData(50,50,80,80).data;
     return buf.some(x=>x>0&&x<255);
    }));
   }
  }
  await p.setViewportSize({width:390,height:844});
  for(const step of ['branches','pair','bone','summary']){
    await p.locator('[data-tab="'+step+'"]').click();
    assert(await p.evaluate(()=>document.body.scrollWidth<=innerWidth));
  }
  assert.deepEqual(errors,[]);
  console.log('Offline six-view review, decision reset, draft detection, round trip and mobile checks passed');
 } finally {await browser.close()}
}
verify(...process.argv.slice(2)).catch(e=>{console.error(e.message);process.exitCode=1});
