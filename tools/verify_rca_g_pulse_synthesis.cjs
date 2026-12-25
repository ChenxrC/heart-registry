// Local QA: node tools/verify_rca_g_pulse_synthesis.cjs ../artifacts/rca_g_pulse_01 <edge.exe> [--preview]
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const folder=path.resolve(process.argv[2]);
const url=pathToFileURL(path.join(folder,"synthesis.html")).href;
const report=JSON.parse(fs.readFileSync(path.join(folder,"learning.json"),"utf8"));
(async()=>{
  const browser=await chromium.launch({executablePath:process.argv[3],headless:true,
    args:["--disable-background-networking","--disable-sync"]});
  try {
    const page=await browser.newPage({offline:true,viewport:{width:1440,height:900}});
    page.setDefaultTimeout(40000);
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    page.on("console",m=>{if(m.type()==="error")errors.push(m.text())});
    page.on("request",r=>{if(!/^(data|file|blob|about):/.test(r.url()))errors.push("network request")});
    await page.goto(url+"?angle=2&step=10");
    await page.waitForSelector('#motion[data-ready="2-16"]');
    assert.equal(await page.locator("#structured").getAttribute("aria-pressed"),"true");
    if(process.argv.includes("--preview"))
      await page.screenshot({path:path.join(folder,"synthesis-preview.png"),fullPage:true});
    const info=await page.evaluate(async()=>{
      const check=(ok,msg)=>{if(!ok)throw Error(msg)};
      check(data.angles.length===5&&data.times.length===65&&data.held.length===data.metrics.test,"counts");
      check(data.times.every((t,k)=>t===6+k/4),"time grid");
      let decoded=0;
      for(const [i,series] of data.frames.entries()){
        check(series.length===65&&data.angles[i].u===i/4,"angle index");
        for(const row of series){
          for(const field of ["geo","synth","raw"]){
            const src=row[field];
            check(src.startsWith("data:image/webp;base64,"),"nonlocal source");
            const img=await load(src);
            check(img.naturalWidth===img.naturalHeight&&img.naturalWidth>0,"decode");
            decoded++;
          }
        }
        $("angles").children[i].click();
        for(const method of ["raw","structured"]){
          $(method).click();
          for(const k of [0,1,16,32,47,64]){
            tick=k;
            await motion();
            check($("motion").dataset.ready===i+"-"+k&&Number($("time").value)===6+k/4,"scrub mismatch");
            check($("geo").dataset.label.startsWith("合成")&&$("synth").dataset.label.includes(methodName()),"missing watermark");
            check(raw===(method==="raw"),"wrong model");
            const src=series[k][raw?"raw":"synth"];
            const c=document.createElement("canvas");c.width=c.height=640;
            const ctx=c.getContext("2d",{willReadFrequently:true});
            ctx.drawImage(await load(src),0,0,640,640);
            const px=ctx.getImageData(68,200,480,32).data;
            const got=$("synth").getContext("2d").getImageData(68,200,480,32).data;
            check(got.every((x,j)=>Math.abs(x-px[j])<=1),"image/source mismatch");
          }
        }
      }
      return {decoded,held:data.held.length,metrics:data.metrics}
    });
    assert.deepEqual(info.metrics,report.metrics);
    await page.locator("#prev").click();await page.waitForFunction(()=>tick===63);
    await page.locator("#next").click();await page.waitForFunction(()=>tick===64);
    await page.locator("#play").click();await page.waitForFunction(()=>playing&&tick<64);
    await page.locator("#play").click();assert.equal(await page.evaluate(()=>playing),false);
    await page.locator('[href="#held"]').click();await page.waitForSelector("#held[data-ready]");
    const results=await page.evaluate(async()=>{
      const values=[];
      for(const [i,r] of data.held.entries()){
        $("heldButtons").children[i].click();
        for(const method of ["raw","structured"]){
          $(method).click();await held();
          if($("held").dataset.ready!==String(i)||!$("heldReal").dataset.label.startsWith("实拍")||
            !$("heldGeo").dataset.label.startsWith("合成")||!$("heldSynth").dataset.label.includes(methodName())||
            !$("heldSynthValue").textContent.includes((raw?r.mae_raw:r.mae_synth).toFixed(2)))
            throw Error("held-out display");
        }
        values.push([r.view,r.frame,r.t,r.mae_geo,r.mae_synth,r.mae_raw])
      }
      return values;
    });
    assert.deepEqual(results,report.held.map(r=>[r.view,r.frame,r.t,r.mae_geo,r.mae_synth,r.mae_raw]));
    await page.locator('[href="#metrics"]').click();await page.waitForSelector("#metrics");
    const values=await page.evaluate(()=>Object.fromEntries([...$("bars").children].map(r=>[r.dataset.metric,r.querySelector("strong").textContent])));
    for(const [k,v] of Object.entries(report.metrics))if(k.startsWith("mae_"))assert.equal(values[k],v.toFixed(2),k);
    assert.match(await page.locator("#phase").textContent(),/没有证据|不足以说明/);
    for(const [width,height] of [[1366,768],[1024,768],[390,844],[360,740]]){
      await page.setViewportSize({width,height});
      for(const panel of ["motion","held","metrics"]){
        await page.locator('[href="#'+panel+'"]').click();
        await page.waitForSelector("#"+panel);
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),panel+" overflow "+width);
      }
    }
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({angles:5,steps:65,images:info.decoded,held:info.held,metrics:Object.keys(values).length,offline:true}));
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
