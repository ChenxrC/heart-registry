// node tools/export_temporal_drr.cjs <out> <edge>
const {chromium}=require('playwright'),{pathToFileURL}=require('node:url'),path=require('node:path');
const {spawn,execFileSync}=require('node:child_process'),{once}=require('node:events'),{Readable}=require('node:stream'),{pipeline}=require('node:stream/promises');
(async()=>{
 const base=path.resolve(process.argv[2]),target=path.join(base,'motion.mp4');
 const browser=await chromium.launch({headless:true,executablePath:process.argv[3],args:['--disable-background-networking','--disable-sync']});
 try{
  const page=await browser.newPage({offline:true,viewport:{width:1600,height:900}});
  const url=pathToFileURL(path.join(base,'compare.html')).href+'?film';
  await page.goto(url);
  await page.locator('body[data-ready="true"]').waitFor();
  const snapshots=[];
  for(let i=0;i<100;i++){
   await page.evaluate(async n=>{window.displaySample(n);await new Promise(requestAnimationFrame)},i);
   const correct=await page.evaluate(n=>[...document.querySelectorAll('.stage')].every(s=>+s.dataset.frame===n),i);
   if(!correct)throw Error('Bad motion frame');
   snapshots.push(await page.screenshot({type:'png'}));
  }
  const proc=spawn('ffmpeg',['-v','error','-y','-f','image2pipe','-framerate','25','-vcodec','png','-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-preset','fast','-movflags','+faststart',target],{stdio:['pipe','ignore','inherit'],windowsHide:true});
  const status=once(proc,'close');await pipeline(Readable.from([...snapshots,...snapshots,...snapshots]),proc.stdin);
  if((await status)[0]!==0)throw Error('Encoding failed');
  execFileSync('ffmpeg',['-xerror','-v','error','-i',target,'-f','null','-'],{windowsHide:true});
  console.log(execFileSync('ffprobe',['-v','error','-show_entries','stream=width,height,nb_frames,duration,codec_name,avg_frame_rate','-of','json',target],{encoding:'utf8',windowsHide:true}));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
