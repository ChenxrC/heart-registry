// Local UI and render QA. Optional silent MP4 records the viewer's actual canvases.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {chromium} = require('playwright');

async function exportMovie(page, file,dual=false) {
  await page.setViewportSize({width:1440,height:1000});
  await page.click('#reset');
  if(dual){
    await page.selectOption('#match','best');
    await page.click('[data-source="2"]');
    await page.selectOption('#timemap','fixed');
  }
  await page.evaluate(() => {
    // Make exactly one camera update per output frame, independent of wall-clock GPU speed.
    active=false;
    seek(0);
    playing=false;
    const screen=document.createElement('canvas');
    screen.width=1360;screen.height=800;
    const c=screen.getContext('2d');
    const label=(x,y,s,size=16,color='#b7c7d6',bold=400)=>{
      c.font=bold+' '+size+'px "Microsoft YaHei",sans-serif';c.fillStyle=color;c.fillText(s,x,y);
    };
    const rect=(x,y,w,h,fill)=>{c.fillStyle=fill;c.fillRect(x,y,w,h)};
    window.recordFrame=(index)=>{
      const time=index/60;
      const amount=Math.min(1,Math.max(0,Math.min((time-.5)/9.5,(15.5-time)/5)));
      if(useJoint()){
        $('timemap').value=time<8?'fixed':'warp';
        if(index===480)refreshMethod();
        panes[0].time=pairing.first;panes[0].reverse=false;
        advanceClock(panes[0],pairing.first,pairing.last,time*500/C[0].dt,true);
        pairClocks(0);
      }else{
      driver=time<8?0:1;
      panes.forEach((pane,k)=>{
        const v=C[k];
        // At the view cut each run reaches its own reference, the same static 3D path.
        const cycle=2*(v.last-v.first);
        pane.time=v.reference;pane.reverse=false;
        advanceClock(pane,v.first,v.last,((time-8)*500/v.dt%cycle+cycle)%cycle,true);
      });
      }
      selectFrame();seek(amount*L);
      const key=jointKey();
      const view=document.querySelector('#scene canvas');
      const bg=c.createRadialGradient(508,390,20,508,390,600);
      bg.addColorStop(0,'#1b3346');bg.addColorStop(1,'#08121e');
      rect(0,0,1360,800,'#09111a');rect(20,75,980,620,bg);
      label(25,48,key?'右冠联合重建  /  双视角导丝回投':'右冠运动插值  /  模拟导丝',28,'#e5f3fd',600);
      label(1032,46,'原片往返   ·   0.5×   ·   研究演示',18,'#edc481');
      const factor=Math.min(980/view.width,620/view.height);
      const w=view.width*factor,h=view.height*factor,x=510-w/2,y=385-h/2;
      c.drawImage(view,x,y,w,h);
      const mark=document.getElementById('tip');
      const px=x+parseFloat(mark.style.left)*w/view.clientWidth;
      const py=y+parseFloat(mark.style.top)*h/view.clientHeight;
      c.beginPath();c.arc(px,py,10,0,Math.PI*2);c.strokeStyle='#77f5ff';c.lineWidth=2;c.stroke();
      label(46,113,key?((time<8?'固定帧差':'非线性配对')+'    /    S1 '+panes[0].index+'  ·  S2 拟合 '+key.s2.toFixed(2)+'    /    '+(key.used.length?'约束点 '+key.used.join(' ').toUpperCase():'仅主干')):'静态 CT 参考    /    S'+(driver+1)+' 三维插值    /    '+panes[driver].sample.toFixed(2)+' 帧',17);
      label(49,667,'模拟导丝',17,'#ffcf70');label(151,667,'尖端',17,'#77f5ff');
      for(let i=0;i<2;i++){
        const y0=75+i*314;
        c.drawImage(document.getElementById('v'+(i+1)),1028,y0,306,306);
        if(key||i===driver){c.strokeStyle='#6af1df';c.lineWidth=2;c.strokeRect(1028,y0,306,306)}
        rect(1036,y0+8,key?228:176,30,'#101a26df');
        label(1045,y0+29,'S'+(i+1)+'   原帧 '+panes[i].index+(key?'   均距 '+key.mean[i].toFixed(1)+' px':driver===i?'   驱动':'   独立'),16,key||driver===i?'#6af1df':'#ffffff');
        if(C[i].frames[panes[i].index].review){
          rect(1244,y0+268,82,30,'#101a26df');label(1258,y0+289,'待复核',16,'#ffcf70');
        }
      }
      rect(26,725,1308,6,'#263c50');rect(26,725,1308*amount,6,'#ffd578');
      label(26,770,(time<10.5?'推进   ':'回撤   ')+(amount*100).toFixed(1)+'%',20,'#ffd578',600);
      label(644,769,key?'两路异步采集    /    静态 CT 参考    /    三维深度未验证    /    非临床导航':'两路异步采集    /    三维插值 · 保留基准深度    /    原帧回投    /    非临床导航',18);
      return screen.toDataURL('image/jpeg',.95).split(',')[1];
    };
  });
  await encodeMovie(page,file,60,960);
}

async function exportPhaseMovie(page,file){
  await page.setViewportSize({width:1440,height:920});
  await page.evaluate(()=>{
    active=false;playing=false;direction=0;
    document.getElementById('compare').click();
    const canvas=document.createElement('canvas');
    canvas.width=1200;canvas.height=840;
    const c=canvas.getContext('2d');
    const text=(x,y,value,color='#aec5d8',size=18,weight=400)=>{
      c.font=weight+' '+size+'px "Microsoft YaHei",sans-serif';
      c.fillStyle=color;c.fillText(value,x,y);
    };
    const rect=(x,y,w,h,color)=>{c.fillStyle=color;c.fillRect(x,y,w,h)};
    window.recordFrame=index=>{
      const [key,title,start]=index<128?['equal_index','同帧号对照',0]:
        index<320?['best','分叉配对 · 主候选',128]:['alternative','分叉配对 · 备选',320];
      if(document.getElementById('match').value!==key){
        document.getElementById('match').value=key;applyMatch();
      }
      panes[0].time=pairing.first;panes[0].reverse=false;
      advanceClock(panes[0],pairing.first,pairing.last,(index-start)/8,true);
      pairClocks(0);selectFrame();update(distance);
      rect(0,0,1200,840,'#0a121c');
      text(44,45,title,'#e5f3fd',27,600);
      text(435,43,'S2 − S1   '+offsetLabel(pairing.lag)+' 帧     /     '+pairing.count+' 对原帧','#b8d1e5',20);
      text(894,43,'间距相关系数  '+pairing.r.toFixed(3),'#7eeee0',21,600);
      for(const [k,pane] of panes.entries()){
        const x=46+564*k,mark=phase.observations[k][pane.index];
        c.drawImage(pane.ctx.canvas,x,72,544,544);
        rect(x+9,81,148,34,'#0b1826ec');
        text(x+19,105,'S'+(k+1)+'    原帧 '+pane.index,k?'#ffd477':'#69e8ed',19,600);
        const note=C[k].frames[pane.index].review?'待复核   ':'';
        rect(x+318,570,216,36,'#0b1826ed');
        text(x+332,595,note+'A–B   '+Math.round(mark.span_px)+' px','#eff8ff',18);
      }
      text(49,650,'A   近端候选','#ffd477',18,600);
      text(218,650,'B   远端候选','#69e8ed',18,600);
      text(409,650,'虚线圈需复核       /       两路间距各自标准化       /       0.5× 往返播放');
      rect(46,667,1108,116,'#101f2c');
      c.drawImage(document.getElementById('plot'),50,669,1100,110);
      text(46,817,'右冠主干   /   双视角时序分析','#d8e7f2',18,600);
      text(534,817,'无心电同步     ·     仅估计相对运动期相     ·     不可用于临床导航','#edc481');
      return canvas.toDataURL('image/jpeg',.95).split(',')[1];
    };
  });
  await encodeMovie(page,file,30,480);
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
    await page.waitForFunction(()=>document.querySelector('#engine').textContent&&panes.every(p=>p.shown>=0),null,{timeout:15000});
    const percent=async()=>parseFloat(await page.innerText('#percent'));
    const frame=async()=>page.evaluate(()=>panes[driver].index);
    const first=await frame();
    await page.waitForFunction(i=>panes[driver].index!==i,first);
    await page.click('#hold');
    assert(await page.evaluate(()=>!playing&&direction===0));
    assert(await page.evaluate(()=>useJoint()&&!comparing()));
    await page.evaluate(()=>{showFrame(22);seek(.56*L)});
    await page.screenshot({path:path.join(folder,'joint.png')});
    const jointChecks=await page.evaluate(()=>{
      const out=[];
      for(const name of ['best','alternative']){
        $('match').value=name;applyMatch();
        for(const mode of ['fixed','warp']){
          $('timemap').value=mode;$('timemap').onchange();
          const {first,last,lag}=pairing;
          let tested=0,maxTipDiff=0;
          const depths=[];
          for(let i=first;i<=last;i++){
            showFrame(i);
            const key=jointKey();
            if(path!==key.path||panes[1].shown!==i+lag)throw Error('Native joint pose mismatch');
            const n=D.views[0].camera.n_lps;
            depths.push(path[250].reduce((s,x,h)=>s+x*n[h],0));
            for(const frac of [0,.2,.55,.85,1]){
              seek(frac*L);
              const [j,t]=at(distance);
              const p=interpolate(path[j],path[j+1],t);
              for(const k of [0,1]){
                const uv=reproject(D.views[k],p);
                const [x,y]=interpolate(key.projection[k][j],key.projection[k][j+1],t);
                maxTipDiff=Math.max(maxTipDiff,Math.hypot(uv[0]-x,uv[1]-y));
                const rgba=panes[k].ctx.getImageData(Math.round(uv[0]),Math.round(uv[1]),1,1).data;
                if(rgba[0]<230||rgba[1]<250||rgba[2]<250)throw Error('Missing wire tip on raw panel');
                tested++;
              }
            }
            if(i<last){
              showFrame(i+.375);
              if(!curve.interpolated||!Number.isFinite(L))throw Error('Missing intermediate joint curve');
            }
          }
          out.push({name,mode,tested,maxTipDiff,modelDepthRange:Math.max(...depths)-Math.min(...depths)});
        }
      }
      $('match').value='best';applyMatch();$('timemap').value='fixed';$('timemap').onchange();
      showFrame(21);seek(.55*L);
      return out;
    });
    assert(jointChecks.every(c=>c.maxTipDiff<.002&&c.modelDepthRange>0));
    await page.selectOption('#timemap','warp');
    assert(await page.evaluate(()=>jointKey().s2!==panes[1].index));
    await page.click('[data-source="1"]');assert(await page.isDisabled('#timemap'));
    await page.click('[data-source="2"]');assert(await page.isEnabled('#timemap'));
    await page.selectOption('#timemap','fixed');
    await page.click('#compare');
    await page.evaluate(()=>showFrame(24));
    await page.screenshot({path:path.join(folder,'contacts.png'),fullPage:true});
    const phaseChecks=await page.evaluate(()=>{
      const out=[];
      for(const key of ['best','alternative','equal_index']){
        document.getElementById('match').value=key;applyMatch();
        const {lag,first,last}=pairing;
        showFrame(first);
        const pairs=new Set();
        for(let frame=0;frame<=16*(last-first);frame++){
          advance(C[0].dt/8);update(distance);
          if(panes[1].shown-panes[0].shown!==lag||
             panes[0].reverse!==panes[1].reverse||Math.abs(panes[1].sample-panes[0].sample-lag)>1e-8)
            throw Error('Pairing drift');
          pairs.add(panes[0].shown);
        }
        if(pairs.size!==last-first+1)throw Error('Pair skipped');
        selectDriver(1);showFrame(first+lag+1);
        if(panes[0].shown!==first+1)throw Error('Reverse seek failed');
        selectDriver(0);
        out.push({key,lag,pairs:pairs.size});
      }
      return out;
    });
    assert.deepEqual(phaseChecks.map(v=>v.lag),[-4,3,0]);
    await page.selectOption('#match','best');
    await page.evaluate(()=>showFrame(22));
    await page.screenshot({path:path.join(folder,'alignment.png'),fullPage:true});
    await page.setViewportSize({width:390,height:844});
    await page.screenshot({path:path.join(folder,'paired-mobile.png'),fullPage:true});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth===innerWidth));
    await page.setViewportSize({width:1440,height:920});
    await page.click('#model');await page.click('[data-source="2"]');
    await page.waitForFunction(()=>document.querySelector('#scene canvas').clientWidth>0);
    await page.screenshot({path:path.join(folder,'paired-model.png')});
    await page.selectOption('#scope','all');
    assert.equal(await page.inputValue('#match'),'free');
    await page.selectOption('#scope','bounce');
    const motion=await page.evaluate(()=>{
      const info={states:0,turns:0,maxProjectionOvershoot:0,maxDepthError:0,maxArcError:0};
      for(const [k,v] of C.entries()){
        const camera=D.views[k].camera;
        for(let j=v.first;j<v.last;j++){
          const a=v.frames[j],b=v.frames[j+1];
          if(poseAt(v,j)!==a||poseAt(v,j+1)!==b)throw Error('Native frame bypass failed');
          for(let f=1;f<16;f++){
            const p=poseAt(v,j+f/16);
            if(!p.interpolated||!Number.isFinite(p.arc[end]))throw Error('Missing intermediate pose');
            info.states++;
            for(let h=0;h<=end;h++){
              const uv=reproject(D.views[k],p.path[h]);
              for(let d=0;d<2;d++){
                const low=Math.min(a.projection[h][d],b.projection[h][d]);
                const high=Math.max(a.projection[h][d],b.projection[h][d]);
                info.maxProjectionOvershoot=Math.max(info.maxProjectionOvershoot,low-uv[d],uv[d]-high);
              }
              const dz=camera.n_lps.reduce((sum,x,d)=>sum+x*(p.path[h][d]-a.path[h][d]),0);
              info.maxDepthError=Math.max(info.maxDepthError,Math.abs(dz));
              if(h){
                const step=Math.hypot(...p.path[h].map((x,d)=>x-p.path[h-1][d]));
                info.maxArcError=Math.max(info.maxArcError,Math.abs(p.arc[h]-p.arc[h-1]-step));
              }
            }
          }
        }
        const endClock={time:v.last-.25,reverse:false};
        sampleClock(endClock,v,false,true);
        if(endClock.sample!==v.last)throw Error('Last native frame skipped in mirrored playback');
        for(const limit of [v.last,v.first]){
          advanceClock(endClock,v.first,v.last,.25,true);
          if(endClock.time!==limit)throw Error('Missed reflected endpoint');
          advanceClock(endClock,v.first,v.last,.25,true);
          if(Math.abs(endClock.time-limit)!==.25)throw Error('Jump at reversal');
          info.turns++;
          advanceClock(endClock,v.first,v.last,v.last-v.first-.5,true);
        }
        if(poseAt(v,v.first-.2)!==null||poseAt(v,v.last+.5)!==v.frames[v.last])throw Error('Unobserved interval bridged');
        const wrapped={time:v.last+.8,reverse:false};
        advanceClock(wrapped,v.first,v.last,.2,false);
        if(wrapped.time!==v.first)throw Error('Sequential replay failed');
      }
      return info;
    });
    assert.equal(motion.states,285);
    assert(motion.maxArcError<1e-8 && motion.maxDepthError<1e-6 && motion.maxProjectionOvershoot<1e-6);
    assert.equal(await page.inputValue('#scope'),'bounce');assert(await page.isChecked('#smooth'));
    await page.evaluate(()=>{showFrame(16.375);seek(.42*L)});
    const interpolated=await page.evaluate(()=>({native:panes[0].index,t:panes[0].sample,curveChanged:path!==C[0].frames[16].path}));
    assert.deepEqual(interpolated,{native:16,t:16.375,curveChanged:true});
    await page.screenshot({path:path.join(folder,'preview.png')});
    const scene=()=>page.evaluate(()=>document.querySelector('#scene canvas').toDataURL().slice(-4000));
    const frozen=await scene();
    await page.uncheck('#smooth');
    assert.notEqual(await scene(),frozen);
    assert(await page.evaluate(()=>path===C[0].frames[16].path));
    await page.check('#smooth');
    await page.evaluate(()=>{
      const bar=document.getElementById('timeline');
      bar.value=16.75;bar.dispatchEvent(new Event('input'));
    });
    assert.equal(await frame(),17);
    assert.equal(await page.evaluate(()=>panes[0].sample),16.75);
    await page.click('#prev');assert.equal(await frame(),16);
    await page.click('#next');assert.equal(await frame(),17);
    assert.equal(await percent(),42);
    await page.click('#prev');assert.equal(await frame(),16);
    await page.evaluate(()=>{
      showFrame(16);seek(.42*L);
      for(let i=1;i<=8;i++){
        advance(C[0].dt/8);update(distance);
        if(Math.abs(panes[0].sample-(16+i/8))>1e-8||Math.abs(distance/L-.42)>1e-9)
          throw Error('Playback time or wire progress drifted');
      }
      showFrame(16);
    });
    await page.click('#zero');assert.equal(await percent(),0);
    await page.click('#play');await page.waitForFunction(()=>parseFloat(document.querySelector('#percent').textContent)>4);
    await page.click('#pause');const stopped=await percent();
    await page.waitForTimeout(180);assert.equal(await percent(),stopped);
    await page.click('#back');await page.waitForFunction(t=>parseFloat(document.querySelector('#percent').textContent)<t,stopped);
    await page.click('#pause');assert.equal(await frame(),16);
    await page.selectOption('#rate','.25');
    await page.click('#run');await page.waitForFunction(()=>panes[0].index!==16);await page.click('#run');
    await page.click('[data-source="1"]');
    assert.equal(await page.evaluate(()=>driver),1);
    await page.selectOption('#scope','all');assert.equal(await frame(),0);
    assert(await page.isVisible('#unsupported'));assert(!await page.isVisible('#tip'));
    await page.click('#prev');assert.equal(await frame(),31);
    await page.click('#overlay');
    const checks=await page.evaluate(()=>{
      const diffs=[],extents=[];
      let observed=0,hidden=0,wrong=0;
      for(const k of [0,1]){
        selectDriver(k);
        const v=C[k],pane=panes[k];
        for(let j=0;j<v.count;j++){
          showFrame(j);
          const actual=pane.ctx.getImageData(0,0,512,512).data;
          for(let h=0;h<512*512;h++){
            const value=pane.pixels[j*512*512+h];
            if(actual[4*h]!==value||actual[4*h+1]!==value||actual[4*h+2]!==value||actual[4*h+3]!==255)wrong++;
          }
          if(!curve){
            if(document.getElementById('unsupported').hidden)throw Error('Missing unsupported warning');
            hidden++;continue;
          }
          observed++;
          for(const fraction of [0,.01,.35,.58,.99,1]){
            const control=document.getElementById('progress');
            control.value=10000*fraction;control.dispatchEvent(new Event('input'));
            const [i,t]=at(distance),p=interpolate(path[i],path[i+1],t);
            const expected=interpolate(curve.projection[i],curve.projection[i+1],t),actual=reproject(D.views[k],p);
            diffs.push(Math.hypot(expected[0]-actual[0],expected[1]-actual[1]));
          }
          extents.push(L);
        }
      }
      return {maxTipDiscrepancy:Math.max(...diffs),testedTips:diffs.length,extents,observed,hidden,wrong};
    });
    assert(checks.maxTipDiscrepancy<.002);
    assert.equal(checks.observed,21);assert.equal(checks.hidden,42);assert.equal(checks.wrong,0);
    await page.click('#overlay');await page.selectOption('#scope','bounce');
    await page.selectOption('#rate','1');
    await page.click('#zero');
    for(const k of [1,0]){
      await page.click('[data-source="'+k+'"]');
      const box=await page.locator('#v'+(k+1)).boundingBox();
      const {uv,goal}=await page.evaluate(()=>({uv:curve.projection[300],goal:100*arc[300]/L}));
      await page.mouse.click(box.x+uv[0]/512*box.width,box.y+uv[1]/512*box.height);
      assert(Math.abs(await percent()-goal)<2);
    }
    await page.uncheck('#heart');await page.click('[data-preset=full]');assert(await page.isChecked('#heart'));
    await page.click('[data-preset=home]');await page.check('#depth');
    await page.screenshot({path:path.join(folder,'reference.png')});
    await page.uncheck('#depth');
    for(const preset of ['s1','s2','side','home'])await page.click('[data-preset='+preset+']');
    await page.click('#about');await page.click('#close');
    await page.setViewportSize({width:390,height:844});
    await page.screenshot({path:path.join(folder,'mobile.png'),fullPage:true});
    const width=await page.evaluate(()=>[innerWidth,document.documentElement.scrollWidth]);
    assert.equal(width[0],width[1]);
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(folder,'checks.json'),JSON.stringify({checks,motion,phaseChecks,jointChecks,width,errors},null,2));
    console.log('Viewer checks passed',width);
    if(mode==='joint')await exportMovie(page,path.join(folder,'rca-joint.mp4'),true);
    if(mode==='phase')await exportPhaseMovie(page,path.join(folder,'rca-phase.mp4'));
    if(mode==='movie')await exportMovie(page,path.join(folder,'rca-smooth.mp4'));
    assert.deepEqual(errors,[]);
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
