// Run with a local Playwright installation and browser. Offline only, no image screenshots.
const assert=require('node:assert/strict');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
async function run(){
 const [root,executablePath]=process.argv.slice(2);
 const b=await chromium.launch({headless:true,executablePath,args:['--disable-background-networking']});
 try{
   const p=await b.newPage({viewport:{width:1370,height:970}});
   await p.context().setOffline(true);
   const errors=[];
   p.on('pageerror',e=>errors.push(String(e)));
   p.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('network request')});
   await p.goto(pathToFileURL(path.resolve(root,'index.html')).href);
   await p.waitForSelector('body[data-ready=true]',{timeout:9000});
   for(let j=0;j<3;j++){
     await p.locator('#cases button').nth(j).click();
     assert.equal(await p.locator('canvas').count(),3);
     assert.equal(await p.locator('.hold').count(),1);
     assert.equal(await p.locator('#angles tr').count(),3);
     await p.click('#first');await p.click('#later');await p.click('#reset');
     const contrast=await p.evaluate(()=>Array.from(document.querySelectorAll('canvas'),c=>{
       const d=c.getContext('2d').getImageData(0,0,480,480).data;
       let low=255,high=0;for(let i=0;i<d.length;i+=4){low=Math.min(d[i],low);high=Math.max(d[i],high)}return high-low;
     }));
     assert(contrast.every(x=>x>120));
   }
   await p.locator('#cases button').first().click();
   await p.selectOption('#decision','same');assert.equal(await p.inputValue('#decision'),'pending');
   for(let j=0;j<3;j++)await p.locator('canvas').nth(j).click({position:{x:70,y:90}});
   await p.selectOption('#decision','same');
   await p.click('#first');assert.equal(await p.inputValue('#decision'),'pending');
   await p.click('#reset');assert.equal(await p.inputValue('#decision'),'same');
   // Check the Blob in memory, suppress the actual download of test marks.
   await p.evaluate(()=>{URL.createObjectURL=blob=>{window.json=blob.text();return 'blob:test'};HTMLAnchorElement.prototype.click=()=>{}});
   await p.click('#save');
   const ok=await p.evaluate(async()=>{
     const raw=await window.json,d=JSON.parse(raw);return Object.values(d.votes)[0]==='same'&&d.records[0].views.every(v=>v.frames.some(f=>!!f.normalized_xy))&&!raw.includes('png');
   });assert(ok);
   await p.click('#clear');assert.equal(await p.inputValue('#decision'),'pending');
   for(const width of [1370,800,390]){
    await p.setViewportSize({width,height:900});
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
   }
   assert.deepEqual(errors,[]);
   console.log("Offline review OK: 3 groups, 9 views, 18 previews, independent frame marks, export, responsive.");
 }finally{await b.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});
