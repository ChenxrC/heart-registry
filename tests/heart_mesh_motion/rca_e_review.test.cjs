// CLI smoke test for the generated offline page. No screenshots or real downloads.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:process.env.EDGE_PATH,
    args:['--disable-background-networking','--disable-sync']});
  try {
    const url=pathToFileURL(path.resolve(process.argv[2])).href;
    const page=await browser.newPage({offline:true,acceptDownloads:false});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(!r.url().startsWith('file:')) errors.push('external request')});
    page.on('download',d=>{errors.push('download');d.cancel()});
    await page.addInitScript(()=>{
      window.pending=[];
      HTMLAnchorElement.prototype.click=function(){window.outName=this.download};
      URL.createObjectURL=b=>{window.pending.push(b);return 'blob:stub'};
    });
    page.setDefaultTimeout(5000);
    for(const width of [1440,1024,830,390]){
      await page.setViewportSize({width,height:970});
      await page.goto(url);
      await page.waitForFunction(()=>[...document.querySelectorAll('.error')].length===3&&
        [...document.querySelectorAll('.error')].every(el=>!el.textContent));
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      assert.ok(await page.isDisabled('#export'));
      assert.ok(await page.isDisabled('#s4 [data-choice=same]'));
      await page.click('#cta .layers button:last-child');
      await page.click('#cta .layers button:first-child');
      await page.click('#s4 [aria-label="放大"]');
      const canvas=page.locator('#s4 canvas');
      await canvas.scrollIntoViewIfNeeded();
      const box=await canvas.boundingBox();
      await page.mouse.click(box.x+box.width/2,box.y+box.height/2);
      await page.click('#s4 [data-choice=same]');
      await page.click('#s5 [data-choice=unclear]');
      assert.ok(await page.isEnabled('#export'));
      await page.click('#s4 [data-tool=direction]');
      await canvas.click({position:{x:42,y:57}});
      assert.ok(await page.isDisabled('#export'));
      await page.click('#s4 [data-choice=same]');
      assert.equal(await page.evaluate(()=>pending.length),0);
      await page.click('#export');
      const data=await page.evaluate(async()=>JSON.parse(await pending[0].text()));
      assert.equal(await page.evaluate(()=>outName),'rca_e_branch_review.json');
      assert.equal(data.schema,'rca-e-branch-review-v1');
      assert.equal(data.group,'E');
      assert.ok(data.views[0].root.every(x=>Math.abs(x-119.5)<1.1));
      assert.equal(data.views[0].direction.length,2);
      assert.deepEqual(data.views[1],{series:5,frame:20,root:null,direction:null,decision:'unclear'});
      await page.click('#s4 .clear');
      assert.ok(await page.isDisabled('#export'));
      await page.click('#s4 [data-choice=different]');
      assert.ok(await page.isEnabled('#export'));
      await page.click('details summary');
      for(const p of [67,81,74]){
        await page.click('[data-phase="'+p+'"]');
        await page.waitForFunction(()=>document.querySelector('#phase-img').naturalWidth===240);
        assert.equal(await page.innerText('#phase-label'),p+'%');
      }
      await page.click('#cine-play');
      await page.waitForFunction(()=>document.getElementById('phase-label').textContent!=='74%');
      await page.click('#cine-play');
      console.log('Offline review OK',width);
    }
    assert.deepEqual(errors,[]);
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1});
