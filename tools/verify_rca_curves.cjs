'use strict';
// Only numerical UI assertions. No browser screenshots or trace recording.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

async function verify(folder, executablePath) {
  const browser=await chromium.launch({headless:true,executablePath,args:['--disable-background-networking']});
  try {
    const p=await browser.newPage({offline:true,viewport:{width:1380,height:950}});
    const failures=[];
    p.on('pageerror',e=>failures.push(e.name));
    p.setDefaultTimeout(5500);
    await p.goto(pathToFileURL(path.resolve(folder,'index.html')).href);
    const counts=()=>p.locator('canvas').evaluateAll(list=>list.map(c=>{
      const data=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
      let k=0;
      for(let i=3;i<data.length;i+=4) if(data[i]>0)k++;
      return k;
    }));
    for(const g of ['A','B']){
      await p.locator('[data-g="'+g+'"]').click();
      await p.waitForFunction(l=>loaded.length===3 && group===l,g);
      assert.equal(await p.locator('#error').innerText(),'');
      assert.equal(await p.locator('.frame img').evaluateAll(list=>list.filter(i=>i.naturalWidth===240).length),3);
      const modes=[];
      for(const m of [0,1,2]){
        await p.locator('[data-m="'+m+'"]').click();
        const n=await counts();
        assert(n.every(v=>v>150&&v<18000));
        modes.push(n);
      }
      assert.notDeepEqual(modes[0],modes[1]);
      assert.notDeepEqual(modes[1],modes[2]);
      await p.locator('#compare').click();
      assert.deepEqual(await counts(),[0,0,0]);
      await p.locator('#compare').click();
      assert.deepEqual(await counts(),modes[2]);
      await p.locator('.image').last().click();
      assert.equal(await p.locator('.image.expanded').count(),1);
      await p.locator('.image').last().click();
      await p.locator('summary').first().click();
      assert.equal(await p.locator('#splits tbody tr').count(),3);
      assert.equal(await p.locator('#bone tbody tr').count(),g==='A'?10:4);
      assert.equal(await p.evaluate(()=>document.body.scrollWidth<=window.innerWidth),true);
    }
    await p.setViewportSize({width:390,height:840});
    assert.equal(await p.evaluate(()=>document.body.scrollWidth<=window.innerWidth),true);
    assert.deepEqual(failures,[]);
    console.log('A and B previews, layers, controls and viewport checks passed.');
  } finally { await browser.close(); }
}
verify(...process.argv.slice(2)).catch(e=>{console.error(e.message);process.exitCode=1;});
