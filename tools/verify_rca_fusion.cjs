// Local UI and render QA. Optional silent MP4 records the viewer's actual canvases.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {chromium} = require('playwright');

async function exportMovie(page,file){
  await page.evaluate(()=>{
    tick=false;stop();setRoute('');setMode('joint');$('reset').click();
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
      const part=time<6?0:time<10?1:2;
      if(i===360){setMode('s7');$('front').click()}
      if(i===600){setMode('joint');$('reset').click();$('vessels').checked=false}
      t=18+6*wave(part===1?(time-6)/2:part===0?time/1.5:(time-10)/1.5);
      fraction=.09+.9*Math.min(1,time/5.8);
      refresh();
      ctx.fillStyle='#080f18';ctx.fillRect(0,0,1440,840);
      const title=['01    联合驱动   /   全心网格与右冠','02    S7 独立回放   /   原始描边与拟合','03    同一时间轴   /   三种驱动方式'][part];
      text(30,55,title,29,light);
      text(1042,53,'分次采集　·　未经心电同步验证',20,'#ecbe82');
      if(part===0){
        panel(model,28,90,716,606);
        panel($('v0'),760,90,320,320);panel($('v1'),1090,90,320,320);
        text(770,442,'S1　帧 '+native(),19,light);text(1100,442,'S2　帧 '+(native()-4),19,light);
        panel($('wide'),760,461,235,235);
        text(1018,495,'S7 七帧平均影像',22,light);
        text(1018,536,'━ 网格投影',18,teal);text(1160,536,'┄ 平均网格',18,'#ffdc72');
        text(1018,593,'S7 提供全心形变方式。');
        text(1018,635,'两路右冠造影决定当前时序。');
        text(1018,677,'当前网格位移 RMS   '+$('rms').textContent+' mm',18,teal);
        text(32,739,'蓝 → 绿 → 黄 → 红　表示相对平均网格的位移增大，红色约为 10 模型毫米及以上。',19,teal);
      }else if(part===1){
        panel(model,28,90,680,595);
        panel($('v0'),720,90,340,340);panel($('v1'),1070,90,340,340);
        text(728,468,'人工描边  ·  帧 '+(native()-18),20,'#ffdc72');
        text(1078,468,'叠加原有网格投影',20,teal);
        text(730,546,'全心正位原片共 7 帧，单独回放。',22,light);
        text(730,601,'各帧人工轮廓用于拟合，局部形变参数曾触及上限。');
        text(730,647,'此处没有叠加异步采集的右冠。');
        text(30,738,'S7 仅提供可用的形变参考，无法据此确认三维深度。',19,teal);
      }else{
        for(const [j,m] of ['static','xa','joint'].entries()){
          mode=m;render3D();
          const x=26+j*466;
          text(x+10,130,['平均网格  ·  静态','仅 XA 驱动','DR + XA 联合'][j],23,light);
          panel(model,x,160,456,398);
          text(x+10,608,'位移 RMS    '+$('rms').textContent+' 模型毫米',20,teal);
        }
        text(34,688,'S1 时间轴   '+t.toFixed(2)+' 帧　　·　　同一观察角度与位移色标，隐藏右冠以比较全心运动。',21,light);
        text(34,737,'联合驱动使用 S7 形变分量和 XA 局部运动约束。留帧比较中，两路结果未一致改善。',19,teal);
      }
      ctx.fillStyle='#253748';ctx.fillRect(30,765,1380,3);
      ctx.fillStyle=teal;ctx.fillRect(30,765,1380*time/16,3);
      text(31,807,'研究演示　·　原片保留整数帧，三维插值往返慢放。血管在前景显示，导丝沿中心线模拟。不能用于临床导航。',17);
      return canvas.toDataURL('image/jpeg',.94).split(',')[1];
    };
  });
  await encodeMovie(page,file,60,960);
}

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
    const first=await page.evaluate(()=>t);
    await page.waitForFunction(x=>t!==x,first);
    await page.click('#hold');
    await page.evaluate(()=>{seek(22);fraction=.79;refresh()});
    await page.screenshot({path:path.join(folder,'joint.png'),fullPage:true});
    const checks=await page.evaluate(()=>{
      let maxRoot=0,maxProjection=0,states=0,maxRmsError=0;
      for(const name of ['joint','xa','static','s7']){
        setMode(name);
        for(let i=18;i<=24;i++){
          seek(i);
          maxRmsError=Math.max(maxRmsError,Math.abs(D.motion[name][i-18].rms-Number($('rms').textContent)));
          if(isDR()&&showVessels())throw Error('Unpaired vessel visible');
        }
      }
      setMode('joint');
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
      setRoute('');seek(18);
      return {states,maxRoot,maxProjection,maxRmsError};
    });
    assert(checks.maxRoot<1e-6&&checks.maxProjection<1e-5&&checks.maxRmsError<.006);
    const scene=page.locator('#scene canvas');
    const moving=await scene.screenshot();
    await page.click('[data-mode="xa"]');assert(!moving.equals(await scene.screenshot()));
    await page.click('[data-mode="static"]');assert.equal(await page.innerText('#rms'),'0.00');
    await page.click('[data-mode="s7"]');
    await page.click('#front');await page.click('#next');
    await page.screenshot({path:path.join(folder,'s7.png')});
    await page.click('[data-mode="joint"]');
    await page.click('#net');await page.click('#heat');
    await page.click('#net');await page.click('#heat');
    await page.click('#focus');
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
    if(mode==='movie')await exportMovie(page,path.join(folder,'heart-fusion.mp4'));
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(folder,'qa.json'),JSON.stringify({checks,errors,mode},null,2));
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
