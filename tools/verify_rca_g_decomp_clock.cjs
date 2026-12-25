// Offline QA for every view and trajectory variant. No network access.
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
const path=require('node:path');
const fs=require('node:fs');
(async()=>{
  const folder=path.resolve(process.argv[2]);
  const browser=await chromium.launch({executablePath:process.argv[3]||process.env.EDGE_PATH,headless:true});
  try{
    const errors=[];
    const page=await browser.newPage({offline:true,viewport:{width:1366,height:800}});
    page.on('pageerror',e=>errors.push(String(e)));
    page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
    await page.goto(pathToFileURL(path.join(folder,'clock.html')).href);
    assert.equal(await page.locator('#counter').textContent(),'步 15 / 36');
    await page.screenshot({path:path.join(folder,'clock_preview.png')});
    for(const w of [320,390,680,980,1280,1366]){
      await page.setViewportSize({width:w,height:768});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    }
    const stats=await page.evaluate(async()=>{
      let checked=0;
      const files=new Set();
      for(const s of [1,2,4]){
        $('strength').value=String(s);
        for(const opt of ['dt','mid','ref']){
          $('model').value=opt;
          for(let step=1;step<=36;step++){
            jump(step);
            const actual=$('s3').querySelectorAll('polyline').length;
            const n=D.steps[step-1].obs[1]?6:4;
            const blind=opt==='ref'&&(step===14||step===15);
            if(actual!==n+(blind?2:0))throw Error('overlay count');
            for(const image of document.images){
              if(!files.has(image.src)){
                await image.decode();
                if(image.naturalWidth!==240||image.naturalHeight!==240)throw Error('size');
                files.add(image.src);
              }
              checked++;
            }
          }
        }
      }
      return [files.size,checked];
    });
    assert.deepEqual(stats,[63,648]);
    await page.click('#raw');
    assert.equal(await page.locator('svg polyline').count(),0);
    await page.click('#raw');
    await page.click('[data-id="15"]');
    for(const s of ['4','1','2']){
      const data=JSON.parse(fs.readFileSync(path.join(folder,'missing_'+s+'.json'),'utf8'));
      await page.selectOption('#strength',s);
      for(const row of data.refined.steps){
        await page.click('[data-id="'+row.frame+'"]');
        assert.equal(await page.locator('#hiddenResult strong').textContent(),row.mean.toFixed(2)+' px');
      }
    }
    await page.click('nav a');
    assert(page.url().endsWith('/index.html'));
    assert.deepEqual(errors,[]);
    console.log('Clock QA passed',stats);
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
