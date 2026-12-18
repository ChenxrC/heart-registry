// Local UI and render QA. Optional silent MP4 records the viewer's actual canvases.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {chromium} = require('playwright');

async function exportMovie(page, file) {
  await page.setViewportSize({width:1440,height:1000});
  await page.click('#reset');
  await page.evaluate(() => {
    // Make exactly one camera update per output frame, independent of wall-clock GPU speed.
    active=false;
    seek(0);
    document.getElementById('rotate').click();
    const screen=document.createElement('canvas');
    screen.width=1360;screen.height=800;
    const c=screen.getContext('2d');
    const label=(x,y,s,size=16,color='#b7c7d6',bold=400)=>{
      c.font=bold+' '+size+'px "Microsoft YaHei",sans-serif';c.fillStyle=color;c.fillText(s,x,y);
    };
    const rect=(x,y,w,h,fill)=>{c.fillStyle=fill;c.fillRect(x,y,w,h)};
    window.recordFrame=(index)=>{
      const time=index/24;
      const amount=Math.min(1,Math.max(0,Math.min((time-.5)/9,(14.5-time)/4)));
      seek(amount*L);
      const view=document.querySelector('#scene canvas');
      const bg=c.createRadialGradient(508,390,20,508,390,600);
      bg.addColorStop(0,'#1b3346');bg.addColorStop(1,'#08121e');
      rect(0,0,1360,800,'#09111a');rect(20,75,980,620,bg);
      label(25,48,'右冠主干  /  导丝模拟',28,'#e5f3fd',600);
      label(1032,46,'双视角静态候选   ·   非临床导航',18,'#edc481');
      const factor=Math.min(980/view.width,620/view.height);
      const w=view.width*factor,h=view.height*factor,x=510-w/2,y=385-h/2;
      c.drawImage(view,x,y,w,h);
      const mark=document.getElementById('tip');
      const px=x+parseFloat(mark.style.left)*w/view.clientWidth;
      const py=y+parseFloat(mark.style.top)*h/view.clientHeight;
      c.beginPath();c.arc(px,py,10,0,Math.PI*2);c.strokeStyle='#77f5ff';c.lineWidth=2;c.stroke();
      label(46,113,'CT 心脏参考    /    右冠主干',17);
      label(49,667,'模拟导丝',17,'#ffcf70');label(151,667,'尖端',17,'#77f5ff');
      for(let i=0;i<2;i++){
        const y0=75+i*314;
        c.drawImage(document.getElementById('v'+(i+1)),1028,y0,306,306);
        rect(1036,y0+8,112,30,'#101a26df');
        label(1045,y0+29,i?'S2   帧 21':'S1   帧 17',16,'#ffffff');
      }
      rect(26,725,1308,6,'#263c50');rect(26,725,1308*amount,6,'#ffd578');
      label(26,770,(time<10.5?'推进   ':'回撤   ')+(amount*100).toFixed(1)+'%',20,'#ffd578',600);
      label(701,769,'非同步造影     /     三维深度未验证     /     仅模拟沿中心线运动',18);
      return screen.toDataURL('image/jpeg',.95).split(',')[1];
    };
  });
  const proc=spawn('ffmpeg',['-hide_banner','-loglevel','error','-n','-f','image2pipe','-vcodec','mjpeg',
    '-framerate','24','-i','pipe:0','-c:v','libx264','-preset','fast','-crf','17','-pix_fmt','yuv420p',
    '-movflags','+faststart',file],{windowsHide:true,stdio:['pipe','ignore','inherit']});
  const completion=once(proc,'close');
  try{
    for(let i=0;i<360;i++){
      const encoded=await page.evaluate(i=>window.recordFrame(i),i);
      if(!proc.stdin.write(Buffer.from(encoded,'base64')))await once(proc.stdin,'drain');
      if(i%60===0)console.log('Rendered',i);
    }
  }finally{proc.stdin.end()}
  const [code]=await completion;assert.equal(code,0);
}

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
    await page.waitForFunction(()=>document.querySelector('#engine').textContent&&images.every(i=>i.naturalWidth===512),null,{timeout:15000});
    const percent=async()=>parseFloat(await page.innerText('#percent'));
    await page.screenshot({path:path.join(folder,'preview.png')});
    await page.click('#zero');assert.equal(await percent(),0);
    await page.click('#play');await page.waitForFunction(()=>parseFloat(document.querySelector('#percent').textContent)>3);
    await page.click('#pause');const stopped=await percent();
    await page.waitForTimeout(180);assert.equal(await percent(),stopped);
    await page.click('#back');await page.waitForFunction(t=>parseFloat(document.querySelector('#percent').textContent)<t,stopped);
    await page.click('#pause');
    const checks=await page.evaluate(()=>{
      const diffs=[],extents=[];
      for(const fraction of [0,.01,.35,.58,.99,1]){
        const control=document.getElementById('progress');
        control.value=10000*fraction;control.dispatchEvent(new Event('input'));
        const [i,t]=at(distance),p=interpolate(D.path[i],D.path[i+1],t);
        for(const v of D.views){
          const expected=interpolate(v.projection[i],v.projection[i+1],t),actual=reproject(v,p);
          diffs.push(Math.hypot(expected[0]-actual[0],expected[1]-actual[1]));
        }
        extents.push(distance);
      }
      return {diffs,extents};
    });
    assert(Math.max(...checks.diffs)<.001);
    assert.equal(await percent(),100);
    await page.check('#loop'); await page.click('#play');await page.click('#pause');
    await page.uncheck('#loop');await page.selectOption('#speed','2');
    await page.click('#overlay');assert.equal(await page.getAttribute('#overlay','aria-pressed'),'false');
    await page.click('#overlay');
    for(const id of ['v1','v2']){
      const box=await page.locator('#'+id).boundingBox();
      const uv=await page.evaluate(k=>D.views[k].projection[300],id==='v1'?0:1);
      await page.mouse.click(box.x+uv[0]/512*box.width,box.y+uv[1]/512*box.height);
      assert(Math.abs(await percent()-60)<2);
    }
    await page.uncheck('#heart');await page.click('[data-preset=full]');assert(await page.isChecked('#heart'));
    await page.check('#depth');await page.screenshot({path:path.join(folder,'depth.png')});
    await page.uncheck('#depth');
    for(const preset of ['s1','s2','side','home'])await page.click('[data-preset='+preset+']');
    await page.click('#about');await page.click('#close');
    await page.setViewportSize({width:390,height:844});
    const width=await page.evaluate(()=>[innerWidth,document.documentElement.scrollWidth]);
    assert.equal(width[0],width[1]);
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(folder,'checks.json'),JSON.stringify({checks,width,errors},null,2));
    console.log('Viewer checks passed',width);
    if(mode==='movie')await exportMovie(page,path.join(folder,'rca-guidewire.mp4'));
    assert.deepEqual(errors,[]);
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
