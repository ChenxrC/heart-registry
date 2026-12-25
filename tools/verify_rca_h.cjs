// Local-only checks using synthetic clicks. No download of actual marks.
const {chromium}=require('playwright');
const path=require('node:path'),{pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
(async()=>{
  const root=path.resolve(process.argv[2]);
  const browser=await chromium.launch({executablePath:process.argv[3],headless:true,args:['--disable-background-networking','--disable-sync']});
  try{
    const p=await browser.newPage({offline:true,viewport:{width:1440,height:920}});
    const fails=[];
    p.setDefaultTimeout(4800);
    p.on('pageerror',e=>fails.push(e.message));
    p.on('requestfailed',r=>fails.push(r.url()));
    p.on('request',r=>{if (/^https?:/.test(r.url()))fails.push('network')});
    const visit=async name=>{await p.goto(pathToFileURL(path.join(root,name+'.html')).href)};
    async function ready(tab){
      await p.waitForSelector('.links a[href="#'+tab+'"][aria-current]');
      await p.evaluate(()=>Promise.all([...document.images].map(i=>i.decode())));
      assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),tab+' overflow');
    }
    await visit('index');
    await ready('result');
    assert.equal(await p.locator('.cards .pic img').count(),3);
    if(process.argv.includes('--preview')) await p.screenshot({path:path.join(root,'layout.png')});
    for(const key of ['seed','mode']) for(const b of await p.locator('[data-'+key+']').all()){await b.click();await ready('result')}
    for(const section of await p.locator('.film').all()){
      await section.locator('button').first().click();
      await p.waitForTimeout(620);
      assert.equal(await section.locator('input').inputValue(),'1');
      await section.locator('button').last().click();
      assert.equal(await section.locator('input').inputValue(),'2');
    }
    await visit('methods');await ready('methods');
    assert.equal(await p.locator('.bar').count(),5);
    await visit('review');await ready('review');
    for(const id of [0,1,2]) await p.locator('#cv'+id).click();
    await p.locator('#choice0').selectOption('1');
    await p.locator('#choice1').selectOption('1');
    await p.locator('#hint').click();
    await p.locator('#undo2').click();
    assert.equal(await p.locator('#choice1').inputValue(),'0');
    await p.locator('#next').click();
    assert.match(await p.locator('#count').innerText(),/2 \/ 12/);
    const packet=await p.evaluate(async()=>{
      let b;
      URL.createObjectURL=x=>{b=x;return 'blob:mock'};
      HTMLAnchorElement.prototype.click=()=>{};
      document.querySelector('#save').click();
      return JSON.parse(await b.text());
    });
    // The click is snapped to a whole CSS pixel, then scaled into the preview.
    assert(packet.marks[0].xy[0].every(v=>Math.abs(v-119.5)<.8));
    assert.equal(packet.marks[0].xy[2],null);
    for(const width of [1150,786,390]){
      await p.setViewportSize({width,height:850});
      for(const tab of ['result','methods','review']){
        await p.locator('.links a[href="#'+tab+'"]').click();
        await ready(tab);
      }
    }
    assert.deepEqual(fails,[]);
    console.log('H OK. 3 tabs, 4 widths, 2 short windows, no network requests, simulated export checked.');
  } finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
