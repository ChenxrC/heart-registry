// Read-only study review. Screenshots go to a new local folder.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
async function run(){
  const [root,executablePath,output]=process.argv.slice(2);
  if(!root||!output)throw Error('Expected review folder, browser, new screenshot folder');
  fs.mkdirSync(output,{recursive:false});
  const b=await chromium.launch({headless:true,executablePath,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-background-networking']});
  try{
    const p=await b.newPage({viewport:{width:1370,height:970}});
    const errors=[];
    p.on('pageerror',x=>{errors.push(String(x));console.error(String(x))});
    p.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text())}});
    p.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('Unexpected external request')});
    await p.context().setOffline(true);
    await p.goto(pathToFileURL(path.resolve(root,'index.html')).href);
    await p.waitForSelector('body[data-ready=true]',{timeout:12000});
    await p.waitForTimeout(1000);
    await p.screenshot({path:path.join(output,'overview.png')});
    await p.waitForSelector('#scene[data-ready=true]',{timeout:12000});
    assert.equal(await p.locator('#rootTable tbody tr').count(),3);
    const sample=()=>p.evaluate(()=>document.querySelector('#scene canvas').toDataURL().slice(-4096));
    const t0=await sample();
    const box=await p.locator('#scene canvas').boundingBox();
    await p.mouse.move(box.x+120,box.y+165);await p.mouse.down();
    await p.mouse.move(box.x+175,box.y+135,{steps:4});await p.mouse.up();
    assert.notEqual(await sample(),t0);
    await p.click('#home');await p.click('#play');
    await p.waitForFunction(()=>document.getElementById('frame').value==='6');
    await p.click('#play');
    await p.click('#rootTable button[data-t="4"]');
    assert.equal(await p.inputValue('#frame'),'4');
    for(const name of ['static','xa','contact','joint'])await p.selectOption('#model',name);
    for(const k of ['reference','legacy','fit'])await p.selectOption('#projection',k);
    for(const k of ['obs','mark','side','compare','edge']){await p.uncheck('#'+k);await p.check('#'+k)}
    await p.fill('#s7','5');
    assert.equal(await p.inputValue('#frame'),'4');
    for(const k of ['cardiac','whole','dynamic','superior'])await p.selectOption('#which',k);
    for(const k of ['heart','spine','second','evidence'])await p.locator('#'+k).screenshot({path:path.join(output,k+'.png')});
    for(const k of ['0','-1','-2'])await p.selectOption('#lag',k);
    await p.fill('#bframe','3');
    assert.equal(await p.inputValue('#s7'),'5');
    assert.equal(await p.locator('#folds tbody tr').count(),7);
    await p.setViewportSize({width:390,height:844});
    await p.waitForTimeout(300);
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    assert.deepEqual(errors,[]);
    console.log('Local review OK. Offline, 3D, playback, marks, overlays, series clocks, mobile.');
  }finally{await b.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});
