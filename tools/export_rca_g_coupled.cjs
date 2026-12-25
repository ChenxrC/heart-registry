// Offline talk clip. Requires the G viewer, Playwright, Edge, ffmpeg and ffprobe.
// node tools/export_rca_g_coupled.cjs <folder> <path to Edge> [--focus]
// Capture solved samples in the native WebGL view. No screen recording, no
// synthetic transitions and no copying of the source images to a scratch dir.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {spawn, execFileSync} = require('node:child_process');
const {once} = require('node:events');
const {Readable} = require('node:stream');
const {pipeline} = require('node:stream/promises');
const {chromium} = require('playwright');

const width=1400, height=840, fps=15;
const focus=process.argv.includes('--focus');
const localURL=file=>pathToFileURL(file).href;

// The video has no interactive controls. Keep all image, pose and residual
// updates in the original page. Change only the surrounding presentation UI.
async function present(page, file) {
  await page.goto(localURL(file)+'#tick=0');
  await page.locator('#stage[data-ready="true"] canvas').waitFor();
  assert.equal(await page.locator('#stage').getAttribute('data-engine'),'webgl');
  assert.equal(await page.locator('#clip').inputValue(),'0');
  if(focus)await page.locator('#focus').click();
  assert.equal(await page.locator('#focus').getAttribute('aria-pressed'),String(focus));
  await page.mouse.move(1,1);
  await page.evaluate(fps=>{
    const $=id=>document.getElementById(id);
    document.activeElement.blur();
    document.querySelector('nav').insertAdjacentHTML('beforeend','<b id="part"></b><span id="interval"></span>');
    document.querySelector('.actions').insertAdjacentHTML('beforeend','<b id="clock"></b><span id="repeat"></span>');
    $('project').textContent='动态回投';
    $('forks').textContent='分叉';
    $('detect').textContent='XA 主干';
    document.querySelector('.scrub small').textContent='实拍刻度 · 橙 S2  蓝 S3';
  },fps);
  await page.addStyleTag({content:
    '#reset,#best,#anchor,#raw,.stageTools,nav a,nav label,.cameraTools,.phaseTools,.modes,.actions button,.actions select{display:none!important}'+
    'nav{color:var(--dim);font-size:16px;gap:16px}'+
    'nav b,.actions b{color:var(--green);font-size:17px}'+
    'nav b{border:1px solid #326a62;border-radius:7px;padding:5px 12px;background:#11342f}'+
    '.actions{gap:15px;color:var(--dim);font-size:15px}'+
    '.layers button{font-size:15px;padding:6px 11px}'+
    '#forks:disabled{opacity:.55}'+
    '.legend,.readout,.sample,.cameraTools,.readout strong,small,.bestBox b,#bestText,#counter,#current,#kind,.status small,.displayMode,.metrics{font-size:15px}'+
    '.displayMode{top:51px}#signal,.metrics output{font-size:16px}.status{min-height:51px}'+
    '.sample b,.readout strong{font-size:17px}'+
    '.cameraTools,.scrub small{color:var(--dim)}'+
    '#explain{font-size:15px;min-height:45px}'+
    '.status{gap:11px}footer{font-size:14px}#current{min-width:90px;text-align:center}'+
    '.bestBox div{max-width:365px}.player{gap:28px}'+
    'h2{font-size:20px}h1{font-size:32px}.kicker{font-size:15px}'
  });
  await page.evaluate(()=>document.fonts.ready);
}

async function* capture(page, source) {
  const html=fs.readFileSync(source,'utf8').replaceAll('\r','');
  const start=html.indexOf(',data={"frames":')+',data='.length;
  const {frames,clips,fps:sourceFps}=JSON.parse(html.slice(start,html.indexOf(';\nconst frames=',start)));
  await present(page,source);
  // Include every recorded XA frame in the two full clips. For these clips
  // step by half an XA interval (4 of 8 substeps) at the native playback rate.
  const show=clips[4]?[[4,false]]:[[2,false],[3,false]];
  for(const [id,local] of [[0,false],[0,true],[1,false],...show]){
    const clip=clips[id];if(!clip)continue;
    const stride=id>=2?4:id===1?2:1;
    const seq=Array.from({length:clip.end-clip.start+1},(_,i)=>clip.start+i)
      .filter(i=>(i-clip.start)%stride===0 || i===clip.end || (id>=2&&frames[i]['measured'+id]));
    if(id===4){
      for(const v of [2,3]){
        const captured=new Set(seq.filter(i=>(i-clip.start)%8===0).map(i=>frames[i]['s'+v]));
        assert.deepEqual([...captured],Array.from({length:v===2?27:36},(_,i)=>i+1));
      }
    }else if(id>=2){
      assert.deepEqual(seq.filter(i=>frames[i]['measured'+id]).map(i=>frames[i]['s'+id]),
         Array.from({length:id===2?27:36},(_,i)=>i+1));
    }
    const range=v=>[frames[clip.start]['s'+v],frames[clip.end]['s'+v]].map(x=>+x.toFixed(3)).join('–');
    await page.evaluate(({label,span,local,close,speed,all,dtw})=>{
      const $=id=>document.getElementById(id);
      $('part').textContent=label;
      $('interval').textContent=span;
      $('clock').textContent=dtw?'DTW 路径':speed+'× 速度';
      $('repeat').textContent=dtw?'整步计分':all?'全帧正放':'片段内往返';
      $(local?'local':'whole').click();
      if(($('focus').getAttribute('aria-pressed')==='true')!==close)$('focus').click();
      if(($('probe').getAttribute('aria-pressed')==='true')!==local)$('probe').click();
    },{label:clip.label,span:'S2 '+range(2)+' 帧　·　S3 '+range(3)+' 帧',
       local,close:focus||local,speed:Number((fps*stride/sourceFps).toFixed(2)),all:id>=2,dtw:id===4});
    const sequence=[];
    for(const tick of seq){
      await page.evaluate(i=>{location.hash='tick='+i},tick);
      await page.waitForFunction(i=>{
        const stage=document.getElementById('stage');
        return +stage.dataset.frame===i && stage.dataset.ready==='true';
      },tick);
      await page.evaluate(async ({tick,id,row,layout})=>{
        const $=id=>document.getElementById(id);
        await Promise.all(Array.from(document.images,im=>im.decode()));
        if(+$('clip').value!==id || +$('time').value!==tick ||
           $('kind').dataset.measured!==String(row.measured) ||
           $('stage').dataset.phase!=='joint' || +$('stage').dataset.organFrame!==tick ||
           $('stage').dataset.organs!=='true' || $('stage').dataset.xray!=='true' ||
           $('stage').dataset.layout!==layout || $('stage').dataset.transfer!=='true' ||
           document.documentElement.scrollHeight>innerHeight ||
           document.documentElement.scrollWidth>innerWidth) throw Error('Unexpected frame state');
        for(const v of [2,3]){
          const fig=$('s'+v);
          const label=fig.querySelector('.sample span').textContent;
          const n=Number(label.match(/[\d.]+/)[0]);
          if(Math.abs(n-row['s'+v])>.00051 || fig.querySelector('strong').textContent.endsWith('px')!==(row['e'+v]!=null))
            throw Error('XA frame mismatch');
          const model=fig.querySelector('.projected');
          if((model.getTotalLength()>0)!==(row['p'+v].length>=2))throw Error('Unexpected projected centreline');
        }
        const mark=$('current');
        mark.textContent=mark.dataset.match==='true'?'匹配时刻':id===2||id===3?'单侧估计':'联合运动';
        await new Promise(resolve=>requestAnimationFrame(resolve));
      },{tick,id,row:frames[tick],layout:local?'local':'whole'});
      const picture=await page.screenshot({type:'png',animations:'disabled'});
      if(id>=2)yield picture;
      else sequence.push(picture);
    }
    console.log('Captured',clip.label,local?'local':'whole',seq.length,'samples');
    if(id>=2)continue;
    // Reverse only within the paired intervals.
    const loop=sequence.concat(sequence.slice(1,-1).reverse());
    for(const picture of loop)yield picture;
    yield sequence[0];
  }
}

async function encode(images,target) {
  let count=0;
  async function* pictureStream(){
    for await (const picture of images){
      count++;
      yield picture;
    }
  }
  const ffmpeg=spawn('ffmpeg',[
    '-hide_banner','-loglevel','error','-nostdin','-n',
    '-f','image2pipe','-framerate',String(fps),'-vcodec','png','-i','pipe:0',
    '-map_metadata','-1','-an','-c:v','libx264','-preset','medium','-crf','14',
    '-vf','scale=iw:ih:out_color_matrix=bt709,format=yuv420p',
    '-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709',
    '-movflags','+faststart',target
  ],{windowsHide:true,stdio:['pipe','ignore','inherit']});
  const [exit]=await Promise.all([
    once(ffmpeg,'close'),pipeline(Readable.from(pictureStream()),ffmpeg.stdin)
  ]);
  assert.equal(exit[0],0);
  const info=JSON.parse(execFileSync('ffprobe',[
    '-v','error','-show_streams','-of','json',target
  ],{encoding:'utf8',windowsHide:true}));
  assert.equal(info.streams.length,1);
  const stream=info.streams[0];
  assert.equal(stream.codec_name,'h264');
  assert.equal(stream.pix_fmt,'yuv420p');
  assert.deepEqual([stream.width,stream.height],[width,height]);
  assert.equal(+stream.nb_frames,count);
  assert.equal(stream.avg_frame_rate,fps+'/1');
  assert.ok(Math.abs(+stream.duration-count/fps)<.002);
  execFileSync('ffmpeg',['-v','error','-xerror','-i',target,'-f','null','-'],{windowsHide:true});
  return count;
}

async function playback(page,file,count){
  await page.goto(localURL(file),{waitUntil:'domcontentloaded'});
  const video=page.locator('video');
  await video.waitFor();
  const result=await video.evaluate(async (v,duration)=>{
    v.pause(); v.currentTime=0; v.muted=true; v.loop=false; v.playbackRate=1;
    const done=new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>reject(Error('Playback timed out')),duration+10000);
      v.onended=()=>{clearTimeout(timer);resolve()};
      v.onerror=()=>{clearTimeout(timer);reject(Error('Video decode failed'))}
    });
    await v.play();
    await done;
    return {width:v.videoWidth,height:v.videoHeight,time:v.currentTime,
      frames:v.getVideoPlaybackQuality().totalVideoFrames,
      dropped:v.getVideoPlaybackQuality().droppedVideoFrames};
  },count*1000/fps);
  assert.deepEqual([result.width,result.height],[width,height]);
  assert.ok(Math.abs(result.time-count/fps)<.01);
  assert.ok(result.frames-result.dropped>=count*.9);
  console.log('Edge playback verified',result);
}

(async()=>{
  const folder=path.resolve(process.argv[2]);
  const source=path.join(folder,'cine.html');
  const target=path.join(folder,focus?'rca_motion_focus.mp4':'rca_motion.mp4');
  const temporary=path.join(folder,'rca_motion.pending-'+process.pid+'.mp4');
  if(fs.existsSync(temporary))throw Error('Unexpected pending video');
  const browser=await chromium.launch({headless:true,executablePath:process.argv[3],
    args:['--disable-background-networking','--disable-sync']});
  try{
    const page=await browser.newPage({offline:true,viewport:{width,height},deviceScaleFactor:1});
    const errors=[];
    page.setDefaultTimeout(15000);
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(!/^(file|about|blob|data):/.test(r.url()))errors.push('Unexpected network request')});
    const count=await encode(capture(page,source),temporary);
    assert.deepEqual(errors,[]);
    console.log('WebGL capture complete. Encoded '+count+' frames at '+fps+' fps.');
    await playback(page,temporary,count);
    assert.deepEqual(errors,[]);
    await page.close();
    fs.renameSync(temporary,target);
    console.log('Saved '+path.basename(target)+' ('+fs.statSync(target).size+' bytes).');
  } finally {
    await browser.close();
    if(fs.existsSync(temporary)) fs.unlinkSync(temporary);
  }
})().catch(e=>{console.error(e);process.exitCode=1});
