// Local UI and render QA. Optional silent MP4 records the viewer's actual canvases.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {chromium} = require('playwright');

(async()=>{
  const [pack,browserPath,qaDir,mode]=process.argv.slice(2);
  const folder=path.resolve(qaDir);
  fs.mkdirSync(folder,{recursive:false});
  const browser=await chromium.launch({headless:true,executablePath:browserPath,args:['--enable-unsafe-swiftshader']});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:920}});
    const errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
    page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('Network request')});
    await page.goto(pathToFileURL(path.resolve(pack,'index.html')).href);
    await page.waitForFunction(()=>document.querySelector('#loading').hidden,null,{timeout:20000});
    await page.screenshot({path:path.join(folder,'inside.png'),fullPage:true});
    assert.equal(await page.innerText('#value'),'内 18.61 mm');
    const scene=page.locator('#scene canvas');
    const before=await scene.screenshot();
    await page.click('#solid');
    assert(!before.equals(await scene.screenshot()));
    await page.screenshot({path:path.join(folder,'depth.png'),fullPage:true});
    await page.click('#see');
    await page.click('#far');
    await page.screenshot({path:path.join(folder,'outside.png'),fullPage:true});
    const checks=await page.evaluate(()=>{
      let count=0;
      for(const frame of D.frames){
        $('frames').value=frame.s1;
        for(const name of Object.keys(frame.paths)){
          $('route').value=name;change();
          for(const idx of [0, Math.floor(line().stats.n/2),line().stats.n-1]){
            $('position').value=idx;update();count++;
          }
        }
      }
      return count;
    });
    assert.equal(checks,36);
    await page.setViewportSize({width:390,height:840});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    assert.deepEqual(errors,[]);
    console.log({checks,errors});
    fs.writeFileSync(path.join(folder,'qa.json'),JSON.stringify({checks,errors},null,2));
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
