// Offline talk clip. Requires the G viewer, Playwright, Edge, ffmpeg and ffprobe.
// node tools/export_rca_g_cine.cjs <folder> <path to Edge>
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

const width=1400, height=840, fps=15, repeat=3, last=24;
const cycle=2*last, count=repeat*cycle+1;
const localURL=file=>pathToFileURL(file).href;

// The video has no interactive controls. Keep all image, pose and residual
// updates in the original page. Change only the surrounding presentation UI.
async function present(page, file) {
  await page.goto(localURL(file)+'#tick=0');
  await page.locator('#stage[data-ready="true"] canvas').waitFor();
  assert.equal(await page.locator('#stage').getAttribute('data-engine'),'webgl');
  assert.equal(await page.locator('#clip').inputValue(),'0');
  assert.equal(await page.locator('#clip option:checked').textContent(),'人工分叉段');
  assert.equal(+(await page.locator('#time').getAttribute('max')),last);
  assert.equal(+(await page.locator('#speed').inputValue()),.25);
  await page.locator('#focus').click();
  assert.equal(await page.locator('#focus').getAttribute('aria-pressed'),'true');
  await page.mouse.move(1,1);
  await page.evaluate(()=>{
    const $=id=>document.getElementById(id);
    document.activeElement.blur();
    document.querySelector('nav').insertAdjacentHTML('beforeend','<b>人工分叉段</b><span>S2  12–15 帧　·　S3  19–22 帧</span>');
    document.querySelector('.cameraTools').insertAdjacentHTML('beforeend','<span>仅右冠主干运动，心脏固定</span><span>透视显示</span>');
    document.querySelector('.actions').insertAdjacentHTML('beforeend','<b>0.25× 慢放</b><span>区间往返</span>');
    $('note').textContent='人工确认 4 对 XA 帧，每对 2 处分叉。白色虚线为静态 CTA。回放仅覆盖局部运动区间，未验证心电同步。';
    $('project').textContent='动态回投';
    $('forks').textContent='人工分叉';
    $('detect').textContent='XA 主干';
    $('ref').textContent='静态 CTA';
    document.querySelector('.scrub small').textContent='4 对实帧 · 25 个采样';
  });
  await page.addStyleTag({content:
    '#reset,#best,#anchor,#raw,.stageTools,nav a,nav label,.cameraTools button,.cameraTools small,.actions button,.actions select{display:none!important}'+
    'nav{color:var(--dim);font-size:16px;gap:16px}'+
    'nav b,.actions b{color:var(--green);font-size:17px}'+
    'nav b{border:1px solid #326a62;border-radius:7px;padding:5px 12px;background:#11342f}'+
    '.actions{gap:15px;color:var(--dim);font-size:15px}'+
    '.layers button{font-size:15px;padding:6px 11px}'+
    '#forks:disabled{opacity:.55}'+
    '.legend,.readout,.sample,.cameraTools,.readout strong,small,.bestBox b,#bestText,#counter,#current,#kind,.status small{font-size:15px}'+
    '.sample b,.readout strong{font-size:17px}'+
    '.cameraTools,.scrub small{color:var(--dim)}'+
    '.cameraTools{align-items:center;min-height:31px}'+
    '.status{gap:11px}footer{font-size:14px}#current{min-width:90px;text-align:center}'+
    '.bestBox div{max-width:365px}.player{gap:28px}'+
    'h2{font-size:20px}h1{font-size:32px}.kicker{font-size:15px}'
  });
  await page.evaluate(()=>document.fonts.ready);
}

async function capture(page, source) {
  await present(page,source);
  const pictures=[];
  for(let j=0;j<cycle;j++){
    const tick=Math.min(j,cycle-j);
    await page.evaluate(i=>{location.hash='tick='+i},tick);
    await page.waitForFunction(i=>{
      const stage=document.getElementById('stage');
      return +stage.dataset.frame===i && stage.dataset.ready==='true';
    },tick);
    await page.evaluate(async ({tick,reverse})=>{
      const $=id=>document.getElementById(id);
      await Promise.all(Array.from(document.images,im=>im.decode()));
      if(+$('clip').value!==0 || +$('time').value!==tick ||
         $('kind').dataset.measured!==String(tick%8===0) ||
         $('stage').dataset.organs!=='true' || $('stage').dataset.xray!=='true' ||
         document.documentElement.scrollHeight>innerHeight ||
         document.documentElement.scrollWidth>innerWidth) throw Error('Unexpected frame state');
      for(const v of [2,3]){
        const fig=$('s'+v);
        const label=fig.querySelector('.sample span').textContent;
        const n=Number(label.match(/[\d.]+/)[0]);
        if(n!==(v===2?12:19)+tick/8 || !fig.querySelector('strong').textContent.endsWith('px'))
          throw Error('XA frame mismatch');
        const model=fig.querySelector('.projected');
        if(!(model.getTotalLength()>0))throw Error('Missing projected centreline');
      }
      const mark=$('current');
      mark.textContent=mark.dataset.match==='true'?'匹配时刻':reverse?'反向回放':'正向回放';
      await new Promise(resolve=>requestAnimationFrame(resolve));
    },{tick,reverse:j>last});
    pictures.push(await page.screenshot({type:'png',animations:'disabled'}));
  }
  return pictures;
}

async function encode(images,target) {
  const ffmpeg=spawn('ffmpeg',[
    '-hide_banner','-loglevel','error','-nostdin','-n',
    '-f','image2pipe','-framerate',String(fps),'-vcodec','png','-i','pipe:0',
    '-map_metadata','-1','-an','-c:v','libx264','-preset','medium','-crf','14',
    '-vf','scale=iw:ih:out_color_matrix=bt709,format=yuv420p',
    '-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709',
    '-movflags','+faststart',target
  ],{windowsHide:true,stdio:['pipe','ignore','inherit']});
  function* sequence(){
    for(let j=0;j<count;j++)yield images[j%cycle];
  }
  const [exit]=await Promise.all([
    once(ffmpeg,'close'),pipeline(Readable.from(sequence()),ffmpeg.stdin)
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
}

async function playback(page,file){
  await page.goto(localURL(file),{waitUntil:'domcontentloaded'});
  const video=page.locator('video');
  await video.waitFor();
  const result=await video.evaluate(async v=>{
    v.pause(); v.currentTime=0; v.muted=true; v.loop=false; v.playbackRate=1;
    const done=new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>reject(Error('Playback timed out')),20000);
      v.onended=()=>{clearTimeout(timer);resolve()};
      v.onerror=()=>{clearTimeout(timer);reject(Error('Video decode failed'))}
    });
    await v.play();
    await done;
    return {width:v.videoWidth,height:v.videoHeight,time:v.currentTime,
      frames:v.getVideoPlaybackQuality().totalVideoFrames,
      dropped:v.getVideoPlaybackQuality().droppedVideoFrames};
  });
  assert.deepEqual([result.width,result.height],[width,height]);
  assert.ok(Math.abs(result.time-count/fps)<.01);
  assert.ok(result.frames-result.dropped>=count*.9);
  console.log('Edge playback verified',result);
}

(async()=>{
  const folder=path.resolve(process.argv[2]);
  const source=path.join(folder,'cine.html');
  const target=path.join(folder,'rca_motion.mp4');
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
    const images=await capture(page,source);
    assert.deepEqual(errors,[]);
    console.log('WebGL capture complete. Encoding '+count+' frames at '+fps+' fps.');
    await encode(images,temporary);
    await playback(page,temporary);
    assert.deepEqual(errors,[]);
    await page.close();
    fs.renameSync(temporary,target);
    console.log('Saved '+path.basename(target)+' ('+fs.statSync(target).size+' bytes).');
  } finally {
    await browser.close();
    if(fs.existsSync(temporary)) fs.unlinkSync(temporary);
  }
})().catch(e=>{console.error(e);process.exitCode=1});
