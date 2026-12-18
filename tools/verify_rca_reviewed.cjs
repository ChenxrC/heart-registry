// Local UI and render QA. Optional silent MP4 records the viewer's actual canvases.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {chromium} = require('playwright');

async function encodeMovie(page,file,fps,frames){
  const proc=spawn('ffmpeg',['-hide_banner','-loglevel','error','-n','-f','image2pipe','-vcodec','mjpeg',
    '-framerate',String(fps),'-i','pipe:0','-c:v','libx264','-preset','fast','-crf','17','-pix_fmt','yuv420p',
    '-movflags','+faststart',file],{windowsHide:true,stdio:['pipe','ignore','inherit']});
  const completion=once(proc,'close');
  try{
    for(let i=0;i<frames;i++){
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
    await page.waitForFunction(()=>document.querySelector('#loading').hidden,null,{timeout:20000});
    assert(await page.evaluate(()=>!playing && t===22 && D.marks.length===3));
    for(let j=0;j<3;j++){
      await page.click('#jump-'+j);
      assert(await page.evaluate(j=>lens===D.marks[j] && t===lens.s1,j));
      await page.screenshot({path:path.join(folder,'review-'+j+'.png')});
      await page.click('[data-mode="previous"]');
      assert(await page.evaluate(()=>!!lens));
      await page.click('[data-mode="fit"]');
    }
    await page.click('#whole');
    await page.click('#play');
    const first=await page.evaluate(()=>t);
    await page.waitForFunction(x=>t!==x,first);
    await page.click('#hold');
    await page.evaluate(()=>{seek(22);fraction=.79;refresh()});
    await page.screenshot({path:path.join(folder,'fit.png'),fullPage:true});
    const checks=await page.evaluate(()=>{
      let maxRoot=0,maxProjection=0,states=0;
      for(const method of ['fit','raw','previous']){
       setMode(method);
       for(let i=18;i<=24;i++){
         seek(i);
         if(method==='fit'&&Math.min(...D.frames[i].distance.map((d,j)=>d-D.radii[j]))<=0)throw Error('Crossing');
         if(method==='raw'&&$('inside').textContent==='0.0%')throw Error('Bad baseline');
       }
       for(const name of ['','A','B']){
        setRoute(name);
        const [lo,hi]=limits();
        for(let i=lo;i<=hi;i+=.0625){
          const sample=pose(i);
          if(name&&!sample.branches[name])throw Error('Missing branch');
          for(const branch of Object.values(sample.branches)){
            const origin=atIndex(sample.path,branch.root);
            maxRoot=Math.max(maxRoot,...origin.map((x,j)=>Math.abs(x-branch.path[0][j])));
          }
          for(const f of [0,.43,.89,1]){
            const tip=route(sample,f).tip;
            if(!tip.every(Number.isFinite))throw Error('Invalid tip');
            if(f===1&&Number.isInteger(i)){
              for(let k=0;k<2;k++){
                const frame=D.frames[i];
                const end=(name?frame.branches[name]:frame).projection[k].at(-1);
                const uv=project(tip.map((x,j)=>x-frame.offset[j]),D.cameras[k]);
                maxProjection=Math.max(maxProjection,Math.hypot(uv[0]-end[0],uv[1]-end[1]));
              }
            }
          }
          states++;
        }
      }
      }
      setRoute('');setMode('fit');seek(18);
      return {states,maxRoot,maxProjection};
    });
    assert(checks.maxRoot<1e-6&&checks.maxProjection<1e-5);
    const scene=page.locator('#scene canvas');
    const moving=await scene.screenshot();
    await page.click('[data-mode="raw"]');assert(!moving.equals(await scene.screenshot()));
    await page.screenshot({path:path.join(folder,'raw.png')});
    const occluded=await scene.screenshot();
    await page.click('#xray');
    assert(!occluded.equals(await scene.screenshot()));
    await page.screenshot({path:path.join(folder,'xray.png')});
    await page.click('#front');await page.click('#next');
    await page.click('[data-mode="previous"]');await page.click('#reset');
    await page.screenshot({path:path.join(folder,'previous.png')});
    await page.click('[data-mode="fit"]');
    for(const id of ['marks','net','color','outline','reference','project','vessels']){
      await page.click('#'+id);await page.click('#'+id);
    }
    await page.click('#xray');await page.click('#focus');
    for(const name of ['A','B']){
      await page.selectOption('#route',name);
      await page.evaluate(()=>{t=22;fraction=.98;refresh()});
      await page.screenshot({path:path.join(folder,'branch-'+name+'.png')});
      await page.click('#wire');await page.waitForFunction(()=>fraction!==.98);await page.click('#hold');
    }
    await page.setViewportSize({width:390,height:850});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.setViewportSize({width:1440,height:920});
    assert.deepEqual(errors,[]);
    console.log({checks,errors});
    if(mode==='movie')await exportMovie(page,path.join(folder,'rca-reviewed.mp4'));
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(folder,'qa.json'),JSON.stringify({checks,errors,mode},null,2));
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

async function exportMovie(page,file){
  await page.evaluate(()=>{
    tick=false;stop();setRoute('');setMode('raw');$('reset').click();
    const canvas=document.createElement('canvas');
    canvas.width=1440;canvas.height=840;
    const ctx=canvas.getContext('2d');
    function text(x,y,s,size=19,color='#b1c7d9'){
      ctx.fillStyle=color;ctx.font=size+'px "Microsoft YaHei",sans-serif';ctx.fillText(s,x,y);
    }
    function panel(el,x,y,w,h){
      ctx.fillStyle='#101e2d';ctx.fillRect(x,y,w,h);
      const src=el.width/el.height,w2=Math.min(w,h*src),h2=w2/src;
      ctx.drawImage(el,x+(w-w2)/2,y+(h-h2)/2,w2,h2);
    }
    const model=$('scene').querySelector('canvas');
    const teal='#81eddb',light='#eff6ff';
    const wave=x=>1-Math.abs(1-(x%2));
    window.recordFrame=i=>{
      const time=i/60;
      const j=Math.floor(time/3),m=D.marks[j];
      if(m){
        if(i%180===0){setMode('previous');$('jump-'+j).click();fraction=.34;refresh()}
        if(i%180===72)setMode('fit');
      }else{
        if(i===540){$('whole').click();$('focus').click()}
        t=18+6*wave((time-9)/2);
        fraction=.04+.95*(time-9)/8;
        refresh();
      }
      ctx.fillStyle='#080f18';ctx.fillRect(0,0,1440,840);
      const title=m?'0'+(j+1)+'    分叉 '+m.branch+'    /    '+labels[mode]:'04    动态附着    /    导丝沿主干行进';
      text(30,55,title,29,light);
      text(1042,53,'分次采集　·　未经心电同步验证',20,'#ecbe82');
      panel(model,28,90,716,606);
      panel($('v0'),760,90,320,320);panel($('v1'),1090,90,320,320);
      text(770,445,'S1　帧 '+native(),19,light);text(1100,445,'S2　帧 '+(native()-4),19,light);
      text(770,495,'分叉根部偏差   ·   S1 / S2    (px)',21,light);
      text(925,536,'上版附着',17);text(1082,536,'人工约束后',17);text(1247,536,'留出复测',17);
      for(const [n,mark] of D.marks.entries()){
        const y=578+n*44;
        text(770,y,mark.branch+'  '+mark.s1+' / '+mark.s2,20,n===j?teal:light);
        text(916,y,fmt(mark.before.error_px),18,n===j&&mode==='previous'?teal:light);
        text(1076,y,fmt(mark.after.error_px),18,mode==='fit'?teal:light);
        text(1240,y,fmt(mark.withheld_error_px),18,light);
      }
      text(44,127,'主干在壳内的弧长占比    '+$('inside').textContent,20,light);
      text(44,664,'● 壳外',19,teal);text(145,664,'● 壳内',19,'#ff8073');text(247,664,'● 模拟导丝',19,'#ffdc72');
      text(32,738,m?'＋ 人工根部　　● 粉色为当前回投　　黄色虚线为上版':'按三维深度遮挡　·　主干和分叉随心脏运动',19,teal);
      text(765,738,$('residual').textContent,20,light);
      ctx.fillStyle='#253748';ctx.fillRect(30,765,1380,3);
      ctx.fillStyle=teal;ctx.fillRect(30,765,1380*time/17,3);
      text(31,807,'研究演示　·　影像与数值对应最近原帧，三维插值往返慢放。全心外壳、候选心缘和相机位姿均不能验证冠脉真实位置。',17);
      return canvas.toDataURL('image/jpeg',.94).split(',')[1];
    };
  });
  await encodeMovie(page,file,60,1020);
}
