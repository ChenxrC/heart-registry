'use strict';
// Offline smoke test. No screenshots, pixel data or case coordinates are saved.
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

async function verify(folder, executablePath) {
  const browser=await chromium.launch({headless:true,executablePath,args:['--disable-background-networking']});
  try {
    const p=await browser.newPage({offline:true,viewport:{width:1400,height:960}});
    // Keep test canvases on the same CPU backend across repeated pixel reads.
    // Otherwise Chromium can change rasterizers partway through getImageData.
    await p.addInitScript(()=>{
      const original=HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext=function(type,opts) {
        return original.call(this,type,type==='2d'?{...opts,willReadFrequently:true}:opts);
      };
    });
    p.setDefaultTimeout(4000);
    const errors=[];
    p.on('pageerror',err=>errors.push(err.message));
    p.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,100))});
    p.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('Unexpected network request')});
    const url=pathToFileURL(path.resolve(folder,'index.html')).href;
    await p.goto(url);
    await p.waitForSelector('body[data-ready=true]');
    const click=async sel=>p.locator(sel).click();
    const render=()=>p.evaluate(()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(()=>ok(true)))));
    async function fingerprint(id) {
      await render();
      return p.locator('#'+id).evaluate(canvas=>{
        const data=canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data;
        let a=1,n=0;
        for(let k=0;k<data.length;k+=28) {
          a=Math.imul(a^data[k]^data[k+1]<<8^data[k+2]<<16,16777619);
          if(data[k+3]>32)n++;
        }
        if(n<80)throw Error('Empty canvas');
        return a;
      });
    }
    for(const [name,before,after,gap] of [['A','52.94 px','18.20 px','5.65'],['B','37.43 px','18.57 px','5.28']]){
      await click('#groups button[value='+name+']');
      await click('#presets button[value=all]');
      await click('#marks button[value="0"]');
      await click('#correct button[value="0"]');
      assert.equal(await p.textContent('#error'),before);
      assert.ok((await p.textContent('#gap')).includes(gap));
      const geometry=await fingerprint('scene'), original=await fingerprint('overlay');
      await click('#correct button[value="1"]');
      assert.equal(await p.textContent('#error'),after);
      assert.equal(geometry,await fingerprint('scene'));
      assert.notEqual(original,await fingerprint('overlay'));
      await click('#marks button[value="1"]');
      assert.equal(await p.textContent('#error'),'0.00 px');
      for(const mode of ['close','top','beam','all']){
        await click('#presets button[value='+mode+']');
        await fingerprint('scene');
      }
      for(const i of [0,2,1]){
        await click('#cards button[value="'+i+'"]');
        assert.equal(await p.isDisabled('#correct button[value="1"]'),i!==1);
        assert.equal(await p.getAttribute('#views button[value="'+i+'"]','aria-pressed'),'true');
      }
      for(const id of ['cone','surface','third','plain']){
        const which=id==='plain'?'overlay':'scene';
        const a=await fingerprint(which);
        await click('#'+id);
        assert.notEqual(a,await fingerprint(which));
        await click('#'+id);
      }
      console.log(name,'verified');
    }
    const r=await p.locator('#scene').boundingBox(),x=r.x+r.width/2,y=r.y+r.height/2;
    const start=await fingerprint('scene');
    await p.mouse.move(x,y);await p.mouse.down();await p.mouse.move(x+75,y+45);await p.mouse.up();
    assert.notEqual(start,await fingerprint('scene'));
    await click('#home');assert.equal(start,await fingerprint('scene'));
    await click('#in');assert.notEqual(start,await fingerprint('scene'));
    await click('#home');
    for(const width of [1080,901,770,390,320]){
      await p.setViewportSize({width,height:820});await render();
      assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'overflow '+width);
      await fingerprint('scene');
    }
    await p.goto(url+'#B-close');await p.reload();await p.waitForSelector('body[data-ready=true]');
    assert.equal(await p.getAttribute('#presets button[value=close]','aria-pressed'),'true');
    assert.equal(await p.getAttribute('#groups button[value=B]','aria-pressed'),'true');
    assert.deepEqual(errors,[]);
    console.log('Rotation, zoom, presets and layout checks passed');
  } finally {
    await browser.close();
  }
}
verify(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1});
