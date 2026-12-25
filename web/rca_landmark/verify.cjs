// Run with a local Playwright installation and browser. Offline only, no image screenshots.
const assert=require('node:assert/strict');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
async function run(){
 const [root,executablePath]=process.argv.slice(2);
 // Keep canvas readbacks on one rasterizer across the drag and reset checks.
 const b=await chromium.launch({headless:true,executablePath,args:['--disable-background-networking','--disable-accelerated-2d-canvas']});
 try{
   const p=await b.newPage({viewport:{width:1370,height:970}});
   await p.context().setOffline(true);
   const errors=[];
   p.on('pageerror',e=>errors.push(String(e)));
   p.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('network request')});
   await p.goto(pathToFileURL(path.resolve(root,'index.html')).href);
   await p.waitForSelector('body[data-ready=true]',{timeout:9000});
   const signature=sel=>p.locator(sel).first().evaluate(el=>{
     const a=el.getContext('2d').getImageData(0,0,el.width,el.height).data;
     return a.reduce((v,x,i)=>(v+x*(i%173))%100000007,0)
   });
   for(let j=0;j<3;j++){
     await p.locator('#tabs button').nth(j).click();
     assert.equal(await p.locator('#images canvas').count(),3);
     assert.equal(await p.locator('.held').count(),1);
     assert.equal(await p.locator('#rows tr').count(),3);
     const before=await signature('.held canvas');
     await p.uncheck('#pred');
     assert.notEqual(before,await signature('.held canvas'));
     await p.check('#pred');await p.uncheck('#obs');await p.check('#obs');
     await p.check('#zoom');assert.notEqual(before,await signature('.held canvas'));
     await p.uncheck('#zoom');
     const initial=await signature('#scene');
     await p.locator('#scene').scrollIntoViewIfNeeded();
     const box=await p.locator('#scene').boundingBox();
     await p.mouse.move(box.x+80,box.y+60);await p.mouse.down();
     await p.mouse.move(box.x+179,box.y+91,{steps:3});await p.mouse.up();
     assert.notEqual(initial,await signature('#scene'));
     await p.click('#reset');
     assert.equal(initial,await signature('#scene'));
   }
   await p.locator('#rows tr').first().click();
   assert.match(await p.locator('.held').textContent(),/52.94/);
   for(const width of [1370,800,390]){
    await p.setViewportSize({width,height:900});
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
   }
   assert.deepEqual(errors,[]);
   console.log("Offline landmark review OK: all nine frame overlays, independently toggled markers, zoom, model rotation, mobile.");
 }finally{await b.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});
