// Offline preview of the existing 3D-generated frames, at half playback speed.
const {chromium}=require("playwright");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {spawnSync}=require("node:child_process");
const assert=require("node:assert/strict");
const dir=path.resolve(process.argv[2]||"../artifacts/rca_g_orbit_01");
const src=pathToFileURL(path.join(dir,"index.html")).href;
const executablePath=process.argv[3]||process.env.EDGE_PATH;
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath,args:["--disable-background-networking","--disable-sync"]});
 try{
  const page=await browser.newPage({offline:true,viewport:{width:1440,height:900}});
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  await page.goto(src+"?bg=organ&angle=20&outlines=1&part=1&heart=1");
  await page.waitForFunction(()=>!busy&&document.getElementById("frames").dataset.ready==="synth/20/16");
  const clips=[];
  for(let i=0;i<65;i++){
   const encoded=await page.evaluate(async i=>{
    const c=document.createElement("canvas");c.width=812;c.height=480;
    const pen=c.getContext("2d");
    pen.fillStyle="#081521";pen.fillRect(0,0,c.width,c.height);
    function text(x,y,label,size=16,color="#ebf4fc"){
      pen.font="600 "+size+"px 'Segoe UI','Microsoft YaHei',sans-serif";pen.fillStyle=color;pen.fillText(label,x,y)
    }
    text(10,28,"心肌轮廓",19,heartColors[0]);text(110,27,"白色虚线为 57% 参考",15);
    text(414,28,"心影与右冠",19);text(655,27,"20° · 运动估计",16,"#7ee9db");
    tick=i;
    for(let j=0;j<2;j++){
      bg=j?"full":"organ";outline=!j;
      await show(true);
      const p=document.querySelector("#frames canvas");
      if(playing||!follow||!single||p.dataset.heart!=="moving"||Number(p.dataset.step)!==data.times[i]||p.dataset.bg!==bg)throw Error("Unexpected playback");
      pen.drawImage(p,4+j*404,40,400,400)
    }
    text(10,466,"S3 第 "+data.times[i].toFixed(2)+" 步",16);
    text(168,466,"半速回放",15,"#b7cbdc");
    pen.fillStyle="#274459";pen.fillRect(260,457,304,4);
    pen.fillStyle="#78e7d1";pen.fillRect(260,457,304*i/64,4);
    text(587,466,"三期 CTA + 双视角 XA",15,"#b7cbdc");
    return c.toDataURL().split(",")[1]
   },i);
   clips.push(Buffer.from(encoded,"base64"))
  }
  assert.deepEqual(errors,[]);
  const input=Buffer.concat(clips);
  for(const [suffix,flags] of [
    ["mp4",["-vcodec","libx264","-threads","3","-pix_fmt","yuv420p","-crf","16","-movflags","+faststart"]],
    ["gif",["-filter_complex","split[x][y];[x]palettegen[p];[y][p]paletteuse=dither=none","-loop","0"]]
  ]){
    const r=spawnSync("ffmpeg",["-loglevel","error","-y","-framerate","15","-f","image2pipe","-i","pipe:0",
      ...flags,"-an",path.join(dir,"heart-motion."+suffix)],{input,windowsHide:true});
    if(r.status!==0)throw Error(r.error?.message||r.stderr.toString());
  }
  console.log("Exported",clips.length,"matched positions at 20 degrees.");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
