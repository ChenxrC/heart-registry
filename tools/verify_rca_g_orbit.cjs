// Standalone local QA. Launches only an isolated, headless, offline browser.
// node tools/verify_rca_g_orbit.cjs ../artifacts/rca_g_orbit_01 <Edge or Chrome executable> [--preview]
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const assert=require("node:assert/strict");
const {chromium}=require("playwright");
const folder=path.resolve(process.argv[2]||"../artifacts/rca_g_orbit_01");
const url=pathToFileURL(path.join(folder,"index.html")).href;
const executablePath=process.argv[3]&&!process.argv[3].startsWith("--")?process.argv[3]:process.env.EDGE_PATH;

// Sample the offline model outputs at one instant. No optical flow or cross-fading.
async function sweep(page){
  const images=await page.evaluate(async()=>{
    const c=document.createElement("canvas");c.width=820;c.height=488;
    const ctx=c.getContext("2d"),frames=[];
    ctx.textBaseline="middle";
    const write=(v,x,y,fill,size=17)=>{
      ctx.fillStyle=fill;ctx.font="600 "+size+"px 'Segoe UI','Microsoft YaHei',sans-serif";ctx.fillText(v,x,y)
    };
    const i=data.times.indexOf(19),aqua="#76ead3",warm="#ffc181",ink="#e3f2ff";
    for(const [n,a] of data.angles.entries()){
      const im=await imageFor(data.frames[n][i].synth);
      ctx.fillStyle="#07131e";ctx.fillRect(0,0,820,488);
      const col=a>span?warm:aqua;
      write(a+"°",12,24,col,24);write(tag(a),80,24,col,16);
      write("固定 S3 第 19 步   ·   合成",211,24,ink,16);
      write("主干分段",420,24,ink,17);
      write("主干自重叠率  "+(data.overlaps[n][i]*100).toFixed(1)+"%",640,24,col,16);
      for(const x of [8,412])ctx.drawImage(im,x,48,400,400);
      ctx.lineCap="round";ctx.lineJoin="round";ctx.lineWidth=2.3;
      data.paths[n][i].forEach((part,j)=>{
        ctx.beginPath();ctx.strokeStyle=["#ffe168","#46f7ee","#ff87c6"][j];
        part.forEach(([x,y],k)=>k?ctx.lineTo(412+400*x,48+400*y):ctx.moveTo(412+400*x,48+400*y));
        ctx.stroke()
      });
      write("结构约束扩散    ·    新角度无实拍验证",13,469,"#b5cada",15);
      for(const b of data.angles){
        const x=432+4.5*b;
        if(b===a){ctx.fillStyle="#234157";ctx.fillRect(x-20,454,40,28)}
        write(b+"°",x-(b?14:9),469,b>span?warm:aqua,15)
      }
      frames.push(c.toDataURL("image/png").split(",")[1])
    }
    return frames;
  });
  const series=images.concat(images.slice(1,-1).reverse());
  const result=require("node:child_process").spawnSync("ffmpeg",[
    "-loglevel","error","-y","-framerate","2","-f","image2pipe","-i","pipe:0",
    "-filter_complex","split[x][y];[x]palettegen[p];[y][p]paletteuse=dither=none",
    "-loop","0",path.join(folder,"sweep.gif")
  ],{input:Buffer.concat(series.map(s=>Buffer.from(s,"base64"))),windowsHide:true});
  if(result.status!==0)throw new Error(result.error?.message||result.stderr.toString());
}

(async()=>{
  const browser=await chromium.launch({headless:true,executablePath,
    args:["--disable-background-networking","--disable-sync"]});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:900},offline:true});
    page.setDefaultTimeout(45000);
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    page.on("console",m=>{if(m.type()==="error")errors.push(m.text())});
    page.on("request",r=>{if(!/^(file:|data:|blob:|about:)/.test(r.url()))errors.push("non-local request")});
    // This suite checks exact pixel fidelity against the neutral vessel images.
    await page.goto(url+"?bg=plain");
    const quad="20-40-60-80";
    const ready=key=>page.waitForFunction(k=>document.getElementById("frames").dataset.ready===k&&!busy,key);
    await ready("synth/"+quad+"/16");
    assert.equal(await page.locator("#frames canvas").count(),4);
    if(process.argv.includes("--preview"))await page.screenshot({path:path.join(folder,"preview.png"),fullPage:true});
    if(process.argv.includes("--sweep"))await sweep(page);
    const stats=await page.evaluate(async()=>{
      const check=(ok,msg)=>{if(!ok)throw Error(msg)};
      check(!playing&&tick===16&&!single&&model==="synth","wrong default");
      check(data.angles.length===9&&data.angles.every((a,i)=>a===10*i),"angles");
      check(data.times.length===65&&data.times.every((t,i)=>t===6+i/4),"S3 time grid");
      check(Number.isFinite(span)&&span>0&&span<180,"physical span");
      check($("extent").textContent.includes(span.toFixed(2)),"span readout");
      const compare=document.createElement("canvas");compare.width=compare.height=640;
      const ctx=compare.getContext("2d",{willReadFrequently:true});
      // Confirm text was rendered, not just a data-attribute or an empty badge.
      function watermark(c){
        const raw=c.getContext("2d").getImageData(26,20,103,31).data;
        let light=0,dark=0;
        for(let j=0;j<raw.length;j+=4){if(raw[j]>197)light++;if(raw[j]<95)dark++}
        check(light>=100&&dark>=500&&c.dataset.mark.startsWith("合成"),"missing synthesis watermark");
      }
      function visible(angles,k,field){
        const panels=[...$("frames").children];
        check(panels.length===angles.length,"wrong panel count");
        panels.forEach((p,j)=>{
          const c=p.querySelector("canvas"),a=angles[j];
          check(Number(p.dataset.angle)===a&&Number(c.dataset.step)===data.times[k]&&c.dataset.model===field,
            "unsynchronized panel");
          check(p.dataset.out===String(a>span+1e-6),"wrong interpolation/extrapolation");
          check(p.querySelector(".tag").textContent===(a>span+1e-6?"外推":a===0?"S2 方向":Math.abs(a-span)<1e-6?"S3 方向":"内插"),"coverage label");
          check(c.dataset.mark.includes(a+"°"),"watermark angle");
        });
      }
      async function compareSource(canvas,src){
        ctx.drawImage(await imageFor(src),0,0,640,640);
        for(const y of [132,304,497]){
          const expected=ctx.getImageData(20,y,600,12).data;
          const displayed=canvas.getContext("2d").getImageData(20,y,600,12).data;
          // Hardware and software linear interpolation round differently.
          const difference=displayed.reduce((sum,x,i)=>sum+Math.abs(x-expected[i]),0)/displayed.length;
          check(difference<1&&displayed.every((x,i)=>Math.abs(x-expected[i])<=5),"stale or wrong render");
        }
      }
      visible([20,40,60,80],16,"synth");
      document.querySelectorAll("#frames canvas").forEach(watermark);
      let decoded=0,matched=0;
      check(data.overlaps[6].every(v=>v>.2&&v<1),"60 degree overlap");
      check($("scores").innerText.includes("32.08")||$("scores").textContent.includes("32.08"),"missing held-out result");
      for(const field of ["geo","prior","raw","synth"]){
        model=field;
        single=false;
        for(let k=0;k<65;k++){
          tick=k;
          await show(k===0);
          visible([20,40,60,80],k,field);
          if([0,16,34,64].includes(k)){
            for(const p of $("frames").children){
              const i=data.angles.indexOf(Number(p.dataset.angle));
              await compareSource(p.querySelector("canvas"),data.frames[i][k][field]);matched++;
            }
          }
        }
        single=true;
        for(const [i,a] of data.angles.entries()){
          const series=data.frames[i];
          check(series.length===65,"incomplete series");
          for(let k=0;k<series.length;k+=16){
            await Promise.all(series.slice(k,k+16).map(async row=>{
              const src=row[field];
              check(src.startsWith("data:image/webp;base64,"),"external source");
              const image=await imageFor(src);
              check(image.naturalWidth===400&&image.naturalHeight===400,"invalid image");
              decoded++;
            }));
          }
          angle=a;
          for(const k of [0,16,63,64]){
            tick=k;await show(true);
            visible([a],k,field);
            const canvas=$("frames").querySelector("canvas");
            watermark(canvas);await compareSource(canvas,series[k][field]);matched++;
          }
        }
      }
      check(decoded===9*65*4&&$("failure").hidden,"not all source images decoded");
      tick=16;angle=20;single=false;model="synth";await show(true);
      return {span,decoded,matched};
    });
    await page.locator("#frames [data-angle='40']").click();await ready("synth/40/16");
    await page.locator("#frames [data-angle='40']").click();await ready("synth/"+quad+"/16");
    for(const a of [20,40,60,80]){
      await page.locator('#quick [data-angle="'+a+'"]').click();await ready("synth/"+a+"/16");
    }
    for(let a=0;a<=80;a+=10){
      await page.locator("#angle").fill(String(a));await ready("synth/"+a+"/16");
    }
    await page.locator("#time").fill("9.75");await ready("synth/80/15");
    await page.locator("#quad").click();await ready("synth/"+quad+"/15");
    for(const field of ["raw","prior","geo","synth"]){
      await page.locator('#model [data-key="'+field+'"]').click();
      await ready(field+"/"+quad+"/15");
    }
    await page.locator("#next").click();await ready("synth/"+quad+"/16");
    await page.locator("#prev").click();await ready("synth/"+quad+"/15");
    await page.locator("#reset").click();await ready("synth/"+quad+"/16");
    await page.locator("#marks").click();await page.waitForFunction(()=>marked&&!busy);
    assert.ok(await page.evaluate(()=>[...document.querySelectorAll("#frames canvas")].every(c=>{
      const a=c.getContext("2d").getImageData(0,70,640,570).data;
      return a.some((r,i)=>i%4===0&&r>230&&a[i+2]<145)
    })));
    if(process.argv.includes("--preview"))await page.screenshot({path:path.join(folder,"segments.png"),fullPage:true});
    await page.locator("#scan").click();
    await page.waitForFunction(()=>angle>=20&&scanning&&single&&!busy);
    await page.locator("#scan").click();
    assert.ok(await page.evaluate(()=>!scanning&&tick===16&&!playing));
    await page.locator("#marks").click();await page.locator("#quad").click();await ready("synth/"+quad+"/16");
    await page.locator("#play").click();
    await page.waitForFunction(()=>playing&&tick>17);
    await page.locator("#single").click();
    await page.waitForFunction(()=>playing&&document.querySelectorAll("#frames canvas").length===1);
    await page.locator("#quad").click();
    await page.waitForFunction(()=>playing&&document.querySelectorAll("#frames canvas").length===4);
    await page.locator("#play").click();await page.waitForFunction(()=>!playing&&!busy);
    assert.ok(await page.evaluate(()=>new Set([...document.querySelectorAll("#frames canvas")].map(c=>c.dataset.step)).size===1));
    for(const [width,height] of [[1366,768],[1024,768],[800,900],[390,844],[360,740]]){
      await page.setViewportSize({width,height});
      for(const mode of ["single","quad"]){
        await page.locator("#"+mode).click();
        await page.waitForFunction(()=>!busy);
        const size=await page.evaluate(()=>({
          count:new Set([...document.querySelectorAll("#frames canvas")].map(c=>c.getBoundingClientRect().top)).size,
          overflow:document.documentElement.scrollWidth-innerWidth
        }));
        assert.ok(size.overflow<=1,"overflow at "+width+" "+mode);
        if(width>950&&mode==="quad")assert.equal(size.count,1,"quad is not horizontal");
      }
    }
    await page.goto(url+"?angle=30&step=12.25&model=raw");
    await ready("raw/30/25");
    assert.ok((await page.locator("#original").getAttribute("href")).endsWith("?step=12.25#motion"));
    await page.locator("#original").click();
    await page.waitForSelector("#motion[data-ready$='-25']");
    await page.locator("#orbitPage").click();
    await ready("synth/"+quad+"/25");
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({...stats,steps:65,angles:9,methods:4,offline:true}));
  }finally{await browser.close()}
})().catch(error=>{console.error(error);process.exitCode=1});
