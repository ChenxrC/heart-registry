// node tools/verify_rca_g_anatomy.cjs ../artifacts/rca_g_orbit_01 <Edge or Chrome executable>
// Dynamic checks first, followed by the archived ?heart=0 protocol.
// --sweep is static only. Existing static review images are never overwritten.
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const path=require("node:path");
const fs=require("node:fs");
const {pathToFileURL}=require("node:url");

const folder=path.resolve(process.argv[2]||"../artifacts/rca_g_orbit_01");
const url=pathToFileURL(path.join(folder,"index.html")).href;
const executablePath=process.argv[3]&&!process.argv[3].startsWith("--")?process.argv[3]:process.env.EDGE_PATH;
const quad=[20,40,60,80];

async function makeSweep(page){
  const frames=await page.evaluate(async()=>{
    const out=[],w=330,pad=8;
    const frame=document.createElement("canvas");frame.width=w*3+pad*4;frame.height=w+84;
    const pen=frame.getContext("2d");
    const label=(value,x,y,size,color="#ebf5fc")=>{
      pen.fillStyle=color;pen.font="600 "+size+"px 'Segoe UI','Microsoft YaHei',sans-serif";pen.fillText(value,x,y)
    };
    const fields=["bone","organ","full"],original=bg;
    const i=data.times.indexOf(10);
    for(const [j,a] of data.angles.entries()){
      pen.fillStyle="#081520";pen.fillRect(0,0,frame.width,frame.height);
      const im=await imageFor(data.frames[j][i].synth);
      for(const [k,layer] of fields.entries()){
        const x=pad+(pad+w)*k;
        bg=layer;
        const plate=await backgroundFor(j);
        pen.drawImage(k===2?combine(im,plate):await imageFor(anatomy.images[j][layer]),x,44,w,w);
        label(["后方骨影 · 脊柱估计","心脏与大血管","综合投影 + 右冠"][k],x+3,29,19);
        label(a+"°",x+w-52,29,20,within(a)?"#76ead3":"#ffc181");
      }
      label("G 组   /   CTA 57%    ·    固定 S3 第 10 步    ·    仿真，非实拍",12,w+70,15,"#c6d9e7");
      for(const v of data.angles){
        const x=565+v*5.2;
        if(v===a){pen.fillStyle="#234157";pen.fillRect(x-20,w+49,40,30)}
        label(v+"°",x-(v?13:7),w+70,15,within(v)?"#76ead3":"#ffc181")
      }
      out.push(frame.toDataURL("image/png").split(",")[1])
    }
    bg=original;return out;
  });
  const sequence=frames.concat(frames.slice(1,-1).reverse());
  const result=require("node:child_process").spawnSync("ffmpeg",[
    "-loglevel","error","-y","-framerate","2","-f","image2pipe","-i","pipe:0",
    "-filter_complex","split[x][y];[x]palettegen[p];[y][p]paletteuse=dither=none",
    "-loop","0",path.join(folder,"anatomy-sweep.gif")
  ],{input:Buffer.concat(sequence.map(s=>Buffer.from(s,"base64"))),windowsHide:true});
  if(result.status!==0)throw new Error(result.error?.message||result.stderr.toString());
}

(async()=>{
  const browser=await chromium.launch({headless:true,executablePath,
    args:["--disable-background-networking","--disable-sync"]});
  try{
    const page=await browser.newPage({offline:true,viewport:{width:1440,height:900}});
    page.setDefaultTimeout(30000);
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    page.on("console",m=>{if(m.type()==="error")errors.push(m.text())});
    page.on("request",r=>{if(!/^(file:|data:|blob:|about:)/.test(r.url()))errors.push("external request")});
    const click=s=>page.locator(s).click();
    const bg=name=>click('#background button[data-bg="'+name+'"]');
    const model=name=>click('#model button[data-key="'+name+'"]');
    const capture=file=>page.screenshot({path:path.join(folder,file),fullPage:true});
    const staticShot=async file=>{
      assert.equal(new URL(page.url()).searchParams.get("heart"),"0");
      if(!fs.existsSync(path.join(folder,file)))await capture(file);
    };
    // data-ready alone does not distinguish backgrounds. Require the whole
    // visible set to report the requested state before reading any pixels.
    const ready=(background,field,angles,step,heart="fixed")=>page.waitForFunction(({background,field,angles,step,heart})=>{
      const rows=[...document.querySelectorAll("#frames canvas")];
      const k=Math.round((step-6)*4);
      return !busy&&document.getElementById("frames").dataset.ready===field+"/"+angles.join("-")+"/"+k&&
        document.getElementById("heartMotion").getAttribute("aria-pressed")===String(heart==="moving")&&
        rows.length===angles.length&&rows.every((c,i)=>c.dataset.bg===background&&c.dataset.heart===heart&&
          c.dataset.model===field&&Number(c.dataset.step)===step&&
          Number(c.closest("[data-angle]").dataset.angle)===angles[i]);
    },{background,field,angles,step,heart});

    // Use interior image samples only. The on-canvas synthesis legend and
    // changing time readout cannot satisfy a pixel motion assertion.
    const motionChecks={};
    const inspect=async(name,ref=null,expectChange=true)=>{
      const stats=await page.evaluate(({name,ref})=>{
        const stored=window.heartPixels||(window.heartPixels=new Map());
        const rows=[...document.querySelectorAll("#frames canvas")].map((c,i)=>{
          const x=Math.floor(.05*c.width),y=Math.floor(.14*c.height);
          const a=c.getContext("2d").getImageData(x,y,c.width-2*x,c.height-y-x).data;
          const b=ref?stored.get(ref)[i]:null;
          let changed=0,color=0;
          for(let j=0;j<a.length;j+=4){
            const lo=Math.min(a[j],a[j+1],a[j+2]),hi=Math.max(a[j],a[j+1],a[j+2]);
            if(hi-lo>40)color++;
            if(b&&Math.max(Math.abs(a[j]-b[j]),Math.abs(a[j+1]-b[j+1]),Math.abs(a[j+2]-b[j+2]))>2)changed++;
          }
          return {a,color,changed};
        });
        stored.set(name,rows.map(r=>r.a));
        return rows.map(({color,changed})=>({color,changed}));
      },{name,ref});
      if(ref){
        motionChecks[name]=stats.map(r=>r.changed);
        for(const {changed} of stats)assert.ok(expectChange?changed>32:changed===0,
          name+" vs "+ref+": "+changed+" changed pixels");
      }
      return stats[0].color;
    };
    const toggle=async(id,on)=>{
      await click("#"+id);
      await page.waitForFunction(({id,on})=>!busy&&document.getElementById(id).getAttribute("aria-pressed")===String(on),{id,on});
    };
    const at=async(layer,step,heart="moving")=>{
      await page.locator("#time").fill(String(step));
      await ready(layer,"synth",[20],step,heart);
      assert.ok(await page.evaluate(()=>onlyBackground),"coronary overlay unexpectedly restored");
    };
    await page.goto(url);
    await ready("full","synth",quad,10,"moving");
    assert.equal(await page.locator("#outlines").getAttribute("aria-pressed"),"false");
    const count=await page.evaluate(async()=>{
      let decoded=0;
      for(const view of heart.views){
        if(view.frames.length!==data.times.length)throw Error("Incomplete cardiac sequence");
        for(const f of [view.ref,...view.frames]){
          const pic=await imageFor(f.shade);
          if(pic.naturalWidth!==400||pic.naturalHeight!==400||f.paths.length!==7)throw Error("Bad cardiac projection");
          decoded++
        }
      }
      return decoded
    });
    assert.equal(count,594);
    await capture("heart.png");
    await inspect("initial");
    await toggle("noTree",true);
    await inspect("fullOnly","initial");
    await page.locator("#time").fill("17.5");
    await ready("full","synth",quad,17.5,"moving");
    await inspect("fullMoved","fullOnly");
    await toggle("heartMotion",false);
    await ready("full","synth",quad,17.5);
    await inspect("fullFixed","fullMoved");
    await page.locator("#time").fill("10");
    await ready("full","synth",quad,10);
    await inspect("fullFixedEarlier","fullFixed",false);
    await toggle("heartMotion",true);
    await ready("full","synth",quad,10,"moving");
    await inspect("fullRestored","fullOnly",false);
    await click("#play");
    await page.waitForFunction(()=>playing&&tick>17&&!busy);
    await click("#play");await page.waitForFunction(()=>!playing&&!busy);
    const step=await page.evaluate(()=>Number(document.getElementById("time").value));
    await ready("full","synth",quad,step,"moving");
    assert.ok(await page.evaluate(()=>onlyBackground));

    await page.goto(url+"?bg=organ&angle=20&step=10&heart=1");
    await ready("organ","synth",[20],10,"moving");
    assert.equal(await page.locator("#outlines").getAttribute("aria-pressed"),"false");
    await inspect("organWithTree");
    await toggle("noTree",true);
    const neutral=await inspect("organOnly","organWithTree");
    await toggle("outlines",true);
    await ready("organ","synth",[20],10,"moving");
    const outlined=await inspect("organOutlines","organOnly");
    assert.ok(outlined>neutral+32,"segmentation boundaries must add visible color");
    await capture("heart-segments.png");
    await click('#legend [data-part="1"]');
    await page.waitForFunction(()=>!busy&&part===1);
    await inspect("singlePart","organOutlines");
    await click('#legend [data-part="0"]');
    await page.waitForFunction(()=>!busy&&part===0);
    await inspect("allRestored","organOutlines",false);
    await at("organ",17.5);
    await inspect("outlinesAtLaterTime","organOutlines");
    await toggle("outlines",false);
    await inspect("organMoved","organOnly");
    await toggle("heartMotion",false);
    await ready("organ","synth",[20],17.5);
    await inspect("organFixed","organMoved");
    await at("organ",10,"fixed");
    await inspect("organFixedEarlier","organFixed",false);
    await bg("bone");await ready("bone","synth",[20],10);
    await inspect("boneFixed");
    await bg("full");await ready("full","synth",[20],10);
    await toggle("heartMotion",true);
    await bg("bone");await ready("bone","synth",[20],10,"moving");
    await inspect("boneInstant","boneFixed",false);
    await at("bone",17.5);
    await inspect("boneLater","boneInstant",false);

    // Compare the image interior, excluding labels near the canvas edges.
    // Pixels stay inside the test page. Return only changed fractions.
    const compare=name=>page.evaluate(key=>{
      const saved=window.backgroundTest||(window.backgroundTest={});
      const rows=[...document.querySelectorAll("#frames canvas")].map(c=>{
        const w=Math.floor(.75*c.width),h=Math.floor(.70*c.height);
        return c.getContext("2d").getImageData(Math.floor(c.width/8),Math.floor(.15*c.height),w,h).data;
      });
      const fractions=[];
      for(const earlier of Object.values(saved))rows.forEach((a,i)=>{
        const b=earlier[i];
        let changed=0;
        for(let j=0;j<a.length;j+=4)if(Math.abs(a[j]-b[j])>2)changed++;
        fractions.push(4*changed/a.length);
      });
      saved[key]=rows;
      return fractions;
    },name);
    const differences=[];
    async function backgrounds(angles,step,field,shot=false){
      await ready("full",field,angles,step);
      await compare("full");
      for(const name of ["bone","organ","plain"]){
        await bg(name);await ready(name,field,angles,step);
        if(name==="bone"&&shot)await staticShot("bones.png");
        differences.push(...await compare(name));
      }
      await bg("full");await ready("full",field,angles,step);
      await page.evaluate(()=>delete window.backgroundTest);
    }
    await page.goto(url+"?heart=0");
    await ready("full","synth",quad,10);
    await staticShot("anatomy.png");
    if(process.argv.includes("--sweep")&&!fs.existsSync(path.join(folder,"anatomy-sweep.gif")))await makeSweep(page);
    await backgrounds(quad,10,"synth",true);
    await page.goto(url+"?angle=20&step=10&heart=0");
    await ready("full","synth",[20],10);
    await staticShot("anatomy20.png");
    await backgrounds([20],10,"synth");
    assert.equal(differences.length,30);
    assert.ok(differences.every(n=>n>0.0001),"background switch left an image unchanged");
    const sample=()=>page.evaluate(()=>document.querySelector("#frames canvas").toDataURL());
    const baseline=await sample();
    await click("#noTree");await page.waitForFunction(()=>onlyBackground&&!busy);
    const fixed=await sample();assert.notEqual(fixed,baseline);
    await page.locator("#time").fill("17.5");await ready("full","synth",[20],17.5);
    assert.equal(await sample(),fixed,"static anatomy must not move with time");
    await click("#noTree");await page.waitForFunction(()=>!onlyBackground&&!busy);
    assert.notEqual(await sample(),baseline,"vessel should move with time");
    await page.locator("#opacity").fill("0");await page.waitForFunction(()=>opacity===0&&!busy);
    const off=await sample();await bg("plain");await ready("plain","synth",[20],17.5);
    assert.equal(off,await sample(),"zero opacity restores neutral background");
    await bg("full");await ready("full","synth",[20],17.5);
    assert.equal(await page.evaluate(async()=>{
      let count=0;
      for(const item of anatomy.images)for(const k of ["full","bone","organ"]){
        const im=await imageFor(item[k]);if(im.naturalWidth===400&&im.naturalHeight===400)count++
      }
      return count
    }),27);

    await page.locator("#time").fill("9.75");
    await ready("full","synth",[20],9.75);
    for(const [i,field] of ["geo","prior","raw","synth"].entries()){
      const name=["plain","bone","full","bone"][i];
      await bg(name);await model(field);
      for(let a=0;a<=80;a+=10){
        await page.locator("#angle").fill(String(a));await ready(name,field,[a],9.75);
      }
    }
    await click("#quad");await ready("bone","synth",quad,9.75);
    await click("#play");
    await page.waitForFunction(()=>playing&&tick>16&&!busy);
    await bg("full");await model("geo");
    await page.waitForFunction(()=>!busy&&[...document.querySelectorAll("#frames canvas")]
      .every(c=>c.dataset.bg==="full"&&c.dataset.model==="geo"));
    if(!await page.evaluate(()=>playing))await click("#play");
    const start=await page.evaluate(()=>tick);
    await page.waitForFunction(i=>playing&&tick!==i&&!busy,start);
    await click("#play");await page.waitForFunction(()=>!busy&&!playing);
    const stopped=await page.evaluate(()=>Number(document.querySelector("#time").value));
    await ready("full","geo",quad,stopped);
    for(const [width,height] of [[1440,900],[1366,768],[1024,768],[390,844],[360,740]]){
      await page.setViewportSize({width,height});
      for(const mode of ["single","quad"]){
        await click("#"+mode);
        await ready("full","geo",mode==="quad"?quad:[80],stopped);
        const layout=await page.evaluate(()=>({
          excess:document.documentElement.scrollWidth-innerWidth,
          rows:new Set([...document.querySelectorAll("#frames canvas")].map(c=>c.getBoundingClientRect().top)).size
        }));
        assert.ok(layout.excess<=1,"horizontal overflow at "+width+" "+mode);
        if(mode==="quad"&&width>=1024)assert.equal(layout.rows,1,"desktop views must share a row");
      }
    }
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({offline:true,backgrounds:4,angles:9,models:4,pixelChecks:differences.length,
      minChangedFraction:Math.min(...differences),motionChecks,sizes:5,previews:["heart.png","heart-segments.png"]}));
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
