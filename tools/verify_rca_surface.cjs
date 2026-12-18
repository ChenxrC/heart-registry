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
    tick=false;stop();setFull(true);$('reset').click();
    const canvas=document.createElement('canvas');
    canvas.width=1440;canvas.height=850;
    const ctx=canvas.getContext('2d');
    function text(x,y,s,size=19,color='#b1c7d9'){
      ctx.font=size+'px "Microsoft YaHei",sans-serif';ctx.fillStyle=color;ctx.fillText(s,x,y);
    }
    function panel(el,x,y,w,h){
      ctx.fillStyle='#102030';ctx.fillRect(x,y,w,h);
      const src=el.width/el.height,w2=Math.min(w,h*src),h2=w2/src;
      ctx.drawImage(el,x+(w-w2)/2,y+(h-h2)/2,w2,h2);
    }
    window.recordFrame=i=>{
      const time=i/60;
      const part=time<6?0:time<10?1:time<13?2:3;
      const wave=u=>(1-Math.cos(u*2*Math.PI))/2;
      if(i===360){setFull(false);$('focus').click()}
      if(i===600)setRoute('A');
      if(i===780)setRoute('B');
      if(part===0)t=time*5;
      if(part===1){t=18+6*wave((time-6)/4);fraction=(time-6)/4}
      if(part===2){t=22+wave((time-10)/1.5);fraction=.4+.6*(time-10)/3}
      if(part===3){t=22-2*wave((time-13)/1.5);fraction=.68+.32*(time-13)/3}
      refresh();
      ctx.fillStyle='#080f18';ctx.fillRect(0,0,1440,850);
      const title=['01   /   S1 全段  ·  候选弧线驱动局部网格','02   /   双视角主干  ·  导丝模拟',
                   '03   /   近端候选侧支 A  ·  导丝转入','04   /   远端候选侧支 B  ·  导丝转入'][part];
      text(32,54,title,28,'#e3eff8');
      text(1034,53,'研究演示   ·   期相及空间位置待核实',19,'#efc489');
      panel($('scene').querySelector('canvas'),30,86,654,650);
      if(!part){
        panel($('v0'),704,86,410,410);panel($('crop'),1128,86,282,410);
        text(717,532,'S1   /   第 '+native()+' 帧     ·     有效采样 '+D.arc[native()].points.length+' / 10 行',22,'#edf8ff');
        text(717,578,'●  弧线采样',20,'#63eed4');text(888,578,'━  动态 CT',20,'#ffcf51');text(1060,578,'┄  静态 CT',20,'#c7afff');
        text(717,630,'背景横移   '+$('bg').textContent+' px            扣除后   '+$('dx').textContent+' px',23);
        text(717,684,'参考帧 22 的左缘仍相差约 40 px。',20);
        text(717,720,'只传递相对位移，不能据此确认心缘。',20);
      }else{
        panel($('v0'),700,86,350,350);panel($('v1'),1060,86,350,350);
        text(711,472,'S1   /   帧 '+native(),21,'#edf8ff');text(1070,472,'S2   /   帧 '+(native()-4),21,'#edf8ff');
        text(711,540,'主干回投均距     '+D.frames[native()].mean.map(x=>x.toFixed(2)).join('   /   ')+' px',21);
        text(711,596,'导丝进度   '+$('percent').textContent,22,'#ffcf60');
        ctx.fillStyle='#263648';ctx.fillRect(711,620,680,6);
        ctx.fillStyle='#ffcf60';ctx.fillRect(711,620,680*fraction,6);
        text(711,680,part===1?'主干采用 S1 第 18–24 帧与 S2 第 14–20 帧。':
          part===2?'侧支 A 仅覆盖 S1 第 22–23 帧。':'侧支 B 仅覆盖 S1 第 20–22 帧。');
        text(711,718,'金色为模拟导丝，沿管腔中心线推进。');
      }
      text(33,782,'三维模型  ·  插值 '+t.toFixed(2)+' 帧      /      青绿色为局部网格作用区',18,'#79dbc9');
      text(33,821,'三维插值与慢放仅用于观察。原片保留整数帧。分支身份、心电同步、真实深度及器械力学均未验证。',17);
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
    await page.evaluate(()=>{seek(22);fraction=.87;refresh()});
    await page.screenshot({path:path.join(folder,'surface.png'),fullPage:true});
    const checks=await page.evaluate(()=>{
      let maxRoot=0,maxProjection=0,states=0;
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
                const uv=project(tip,D.cameras[k]);
                maxProjection=Math.max(maxProjection,Math.hypot(uv[0]-end[0],uv[1]-end[1]));
              }
            }
          }
          states++;
        }
      }
      setRoute('');seek(18);
      return {states,maxRoot,maxProjection};
    });
    assert(checks.maxRoot<1e-6&&checks.maxProjection<1e-5);
    await page.click('#full');
    await page.evaluate(()=>{for(let i=0;i<=30;i++)seek(i);seek(18)});
    assert(await page.evaluate(()=>full&&$('wire').disabled&&$('time').max==='30'));
    await page.screenshot({path:path.join(folder,'edge.png')});
    await page.click('#full');
    const scene=page.locator('#scene canvas');
    const moving=await scene.screenshot();await page.click('#drive');
    assert(!moving.equals(await scene.screenshot()));
    await page.click('#drive');
    await page.click('#early');assert.equal(await page.evaluate(()=>native()),2);
    await page.click('#ref');await page.click('#mark');
    await page.locator('#crop').click();await page.locator('#v1').click();
    const points=await page.evaluate(()=>annotations);
    assert.equal(points.length,2);
    assert(points[0].frame===22&&points[1].frame===18);
    assert(Math.abs(points[0].xy[0]-85)<=1&&Math.abs(points[0].xy[1]-164)<=1);
    await page.click('#undo');
    const save=page.waitForEvent('download');
    await page.click('#save');
    const download=await save;
    assert.equal(JSON.parse(fs.readFileSync(await download.path())).points.length,1);
    await download.delete();
    await page.click('#undo');await page.click('#mark');
    await page.check('#project');await page.check('#outline');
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
    console.log({checks,points,errors});
    if(mode==='movie')await exportMovie(page,path.join(folder,'surface.mp4'));
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(folder,'qa.json'),JSON.stringify({checks,errors,mode},null,2));
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
