// Offline QA. Pass a local artifacts/rca_g_forest_01 directory, Edge or
// Chromium executable, then optionally --software or --preview.
const path = require("node:path");
const fs = require("node:fs");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const folder = path.resolve(process.argv[2]);
const url = pathToFileURL(path.join(folder, "cine.html")).href;
const software = process.argv.includes("--software");

// Recompute the two-directed-mean trunk distance from the actual screen
// polylines. Only the model curve is clipped, and only after resampling in
// original detector pixels. No CSS dimension is used in this comparison.
function dense(screen){
  const points=[];
  let dist=0;
  for(let i=0;i<screen.length;i+=2){
    const x=61.5+(screen[i]+.5)*388/240,y=61.5+(screen[i+1]+.5)*388/240;
    const p=points.at(-1);
    if(p)dist+=Math.hypot(p.x-x,p.y-y);
    points.push({x,y,dist});
  }
  const n=Math.floor(dist/.65)+1,out=[];
  let j=1;
  for(let i=0;i<=n;i++){
    const d=dist*i/n;
    while(j<points.length-1&&points[j].dist<d)j++;
    const a=points[j-1],b=points[j],t=(d-a.dist)/(b.dist-a.dist||1);
    out.push({x:a.x+(b.x-a.x)*t,y:a.y+(b.y-a.y)*t});
  }
  return out;
}
function meanNearest(a,b){
  let sum=0;
  for(const p of a){
    let best=Infinity;
    for(const q of b)best=Math.min(best,(p.x-q.x)**2+(p.y-q.y)**2);
    sum+=Math.sqrt(best);
  }
  return sum/a.length;
}
function checkResiduals(display,summary){
  let comparisons=0;
  const equal=(a,b,eps)=>assert.ok(a==null||b==null?a===b:Math.abs(a-b)<eps,"detector residual mismatch");
  for(const [step,row] of display.entries()){
    const report=summary.steps[step];
    for(const [view,r] of row.entries()){
      assert.equal(r.frame,report.pair[view]);
      equal(r.time,report.times[view],1e-6);
      if(!r.observed.length){
        assert.equal(r.current,null);assert.equal(r.baseline,null);
        continue;
      }
      assert.equal(r.observed.length,1);
      const obs=dense(r.observed[0].flat());
      for(const name of ["tree","old"]){
        const model=dense(r[name]).filter(({x,y})=>x>=62&&x<450&&y>=62&&y<450);
        const px=.5*(meanNearest(model,obs)+meanNearest(obs,model));
        equal(px,report.px[name][view],.001);
        equal(px,name==="tree"?r.current:r.baseline,.001);
        comparisons++;
      }
    }
  }
  for(const [id,segment] of Object.entries(summary.segments)){
    for(let v=0;v<=1;v++){
      const unique=new Map();
      for(const [step,row] of display.entries()){
        const item=row[v].support[id];
        assert.equal(item.n,summary.steps[step].direct[id][v]);
        assert.equal(item.n,item.ix.length);
        if(!item.direct)continue;
        if(unique.has(row[v].frame))assert.deepEqual(item,unique.get(row[v].frame));
        unique.set(row[v].frame,item);
      }
      assert.equal(unique.size,segment.n[v]);
      if(id!=="M"){
        const value=unique.size?[...unique.values()].reduce((s,r)=>s+r.px,0)/unique.size:null;
        equal(value,segment.fit.by_view[v],1e-6);
      }
    }
  }
  return comparisons;
}

(async () => {
  const browser = await chromium.launch({
    executablePath:process.argv[3],
    headless:true,
    args:["--disable-background-networking", "--disable-sync", ...(software ? ["--disable-webgl"] : [])]
  });
  try {
    const page = await browser.newPage({viewport:{width:1440,height:900},offline:true});
    const errors = [];
    page.setDefaultTimeout(18000);
    page.on("pageerror",e=>{errors.push(String(e)); console.error(e.message)});
    page.on("console",m=>{if(m.type()==="error")errors.push(m.text())});
    page.on("request",r=>{if(!/^(file:|blob:|about:|data:)/.test(r.url()))errors.push("external request")});
    await page.goto(url+"?step=15&branch=M");
    await page.waitForSelector("#stage[data-ready=true]");
    assert.equal(await page.locator("#stage").getAttribute("data-engine"),software?"canvas":"webgl");
    await page.waitForFunction(()=>[...document.querySelectorAll("main img")].every(p=>p.complete&&p.naturalWidth));
    if (process.argv.includes("--preview")){
      await page.screenshot({path:path.join(folder,"preview.png"),fullPage:true});
    }
    const curves=await page.evaluate(()=>frames.map((row,i)=>["2","3"].map((v,j)=>{
      const copy=(k,n)=>Array.from(main[k+v].subarray(i*n*2,(i+1)*n*2));
      return {frame:row["s"+v],time:row["t"+v],observed:row["c"+v],tree:copy("p",main.n),
        old:copy("old",main.oldN),baseline:row["old"+v],current:main.evidence[i][j].px,
        support:Object.fromEntries(branches.map(b=>[b.id,b.evidence[i][j]]))};
    })));
    const detectorChecks=checkResiduals(curves,JSON.parse(fs.readFileSync(path.join(folder,"summary.json"),"utf8")));
    const stats = await page.evaluate(async () => {
      const check = (ok,msg) => {if(!ok)throw Error(msg)};
      check(!playing&&index===112&&selected===main,"initial 15");
      check(frames.length===36&&branches.length===7&&organs.length===7,"sample counts");
      check(frames[14].s2===10&&frames[14].s3===15,"reported outlier");
      check(tubes.every(p=>p.f.length>0),"missing branch surface");
      check(tubes.reduce((n,p)=>n+p.f.length,0)===surface.f.length,"lost surface faces");
      check(Math.abs(visibleRatio([-30,22,270,22])-.8)<1e-8,"crop ratio");
      const partial=evidencePaths([0,0,1,1,2,2,3,3,4,4],{direct:true,ix:[0,1,3]});
      check(partial.paths[1]==="M0,0L1,1"&&partial.dots[0]===3,"evidence interval");
      const sets=[new Set(),new Set()];
      const original=organs.map(o=>o.v.slice());
      const ensureSurface=()=>{
        check(surface.v.every(Number.isFinite),"invalid vertex");
        for(const p of tubes){
          for(let j=0;j<p.source.length;j++){
            const at=3*p.source[j];
            for(let d=0;d<3;d++){
              check(p.v[3*j+d]===surface.v[at+d],"split border moved");
              check(p.normals[3*j+d]===surface.normals[at+d],"split normal");
            }
          }
          if(p.mesh)check(p.mesh.geometry.attributes.position.array.every((x,i)=>x===p.v[i]),"GPU stale buffer");
        }
      };
      let changed=0;
      let last;
      for(let i=0;i<36;i++){
        seek(i*8);deform();ensureSurface();
        if(mesh.strain?.length)check(!$("strain").hidden&&$("strain").textContent.includes(mesh.strain[i].toFixed(2)),"P95");
        if(last&&surface.v.some((x,j)=>Math.abs(x-last[j])>1e-6))changed++;
        last=surface.v.slice();
        for(let v=2;v<=3;v++){
          const r=frames[i],tile=$("s"+v),f=r["s"+v];
          sets[v-2].add(f);
          check(tile.querySelector("img").src===new URL(data.images[v][f],location.href).href,"backdrop mismatch");
          check(tile.querySelector(".sample span").textContent==="t = "+r["t"+v].toFixed(2),"exposure clock");
          const curves=[...tile.querySelectorAll(".overlayHit")].map(e=>e.getAttribute("d"));
          check(curves.length===7,"missing overlay");
          for(const b of branches){
            const p=sample(b,"p"+v);
            check(p.length===b.n*2&&p.every(Number.isFinite)&&curves.includes(flatLine(p)),"incorrect XY");
            if(i&&frames[i-1]["s"+v]===f){
              check(r["t"+v]===frames[i-1]["t"+v],"two times for one exposure");
              check(p.every((x,j)=>Math.abs(x-b["p"+v][(i-1)*2*b.n+j])<.01),"two projections for one exposure");
            }
          }
        }
      }
      check(changed>0&&sets[0].size===27&&sets[1].size===36,"no motion or incomplete coverage");
      for(let i=0;i<=280;i++){
        seek(i);
        check(displayStep()===Math.round(i/8),"nearest real frame");
        check($("counter").dataset.interp===String(Boolean(i%8)),"interpolation label");
        deform();
        if(i%8===0)continue;
        check($("strain").hidden,"interpolated strain should be absent");
        const n=surface.v.length,k=Math.floor(i/8),alpha=(i%8)/8;
        for(let j=0;j<n;j+=131){
          const {base,delta}=surface;
          const expected=base[j]+mesh.unit*((1-alpha)*delta[n*k+j]+alpha*delta[n*(k+1)+j]);
          check(Math.abs(expected-surface.v[j])<1e-6,"fractional vertex");
        }
      }
      $("step14").click();check(index===104&&frames[displayStep()].s2===9,"14 anchor");
      $("step15").click();check(index===112&&frames[displayStep()].s2===10,"15 anchor");
      $("core").click();draw();
      check(index===110&&displayStep()===14&&$("s2").querySelector("img").alt.includes("10"),"14.75 context");
      const xy=$("pair").innerHTML;
      $("ref").click();draw();
      check(surface.v.every((x,j)=>x===surface.base[j]),"static mesh");
      check(xy===$("pair").innerHTML,"static CTA changed XA");
      $("ref").click();$("next").click();
      check(index===112,"next acquisition");
      $("prev").click();check(index===104,"previous acquisition");
      for(const b of branches){
        b.select.click();check(selected===b&&$("selection").textContent.includes(b.id),"selection");
        for(let i=0;i<36;i++){
          seek(i*8);
          const adopted=b.evidence[i].filter(e=>e.direct).length;
          const mode=adopted===0?"none":adopted===1?"one":!b.common[i]?"apart":lag(i)>.8?"lag":"both";
          check($("risk").dataset.support===mode,"view support warning");
          for(let j=0;j<2;j++){
            const tile=$("s"+(j+2)),e=b.evidence[i][j],text=tile.querySelector(".readout span").textContent;
            check(e.px==null?!text.includes("px"):text.includes(e.px.toFixed(2)+" px"),"score units");
          }
        }
        $("ribbon").children[18].click();check(index===144&&!playing,"evidence ribbon");
        check($("ribbon").querySelectorAll(".observed").length===b.evidence.flat().filter(e=>e.direct).length,"ribbon support");
        $("review").click();draw();check(index===8*(b.review-1),"review target");
        for(let v=2;v<=3;v++){
          const tile=$("s"+v),score=b.evidence[displayStep()][v-2];
          const text=tile.querySelector(".readout span");
          check(text.dataset.direct===String(score.direct),"support label");
          if(score.direct&&score.px!=null)check(text.textContent.includes(score.px.toFixed(2)),"metric");
        }
        $("isolate").click();check(branches.filter(visible).length===1&&$("pair").querySelectorAll(".overlayHit").length===2,"isolation");
        $("prior").click();
        for(let v=2;v<=3;v++){
          const path=$("s"+v).querySelector('path[stroke="#fff"]');
          check(path&&path.getAttribute("d")===flatLine(sample(b,"old"+v)),"prior overlay");
          const old=frames[displayStep()]["old"+v];
          if(b===main&&old!=null)check($("s"+v).querySelector(".readout small").textContent.includes(old.toFixed(2)),"baseline residual");
        }
        $("prior").click();$("showAll").click();
        $("evidenceImage").click();
        await $("evidence").querySelector("img").decode();
        check($("evidence").open,"CTA dialog");
        $("close").click();
      }
      $("right").click();
      for(let i=0;i<36;i++){
        seek(i*8);
        for(let v=2;v<=3;v++){
          const img=$("s"+v).querySelector("img");
          check(img.src===new URL(data.shifted[v][frames[i]["s"+v]],location.href).href,"shifted preview");
          check($("window"+v),"shifted clipping");
          await img.decode();
        }
      }
      $("right").click();$("detected").click();
      $("raw").click();check(!$("pair").querySelector("path"),"raw mode");
      $("raw").click();$("full").click();draw();
      $("focus").click();draw();$("plus").click();draw();check(zoom>1,"zoom");
      if(!$("wire").hidden){
        $("wire").click();draw();check(tubes.every(p=>p.mesh.material.wireframe),"wireframe");$("wire").click();
      }
      $("home").click();draw();
      check(organs.every((p,i)=>p.v.every((x,k)=>x===original[i][k])),"static anatomy moved");
      return {vertices:surface.v.length/3,faces:surface.f.length/3,changed,views:sets.map(s=>s.size),
        paired:Object.fromEntries(branches.map(b=>[b.id,b.paired]))};
    });
    const report=JSON.parse(fs.readFileSync(path.join(folder,"summary.json"),"utf8"));
    for(const [name,count] of Object.entries(stats.paired))
      assert.equal(count,report.segments[name].n_paired_nodes,"common sampled nodes with |Δt| ≤ 0.8");
    await page.locator("#play").click();
    await page.waitForFunction(()=>index<280&&playing);
    await page.locator("#play").click();
    assert.equal(await page.evaluate(()=>playing),false);
    const box=await page.locator("#stage").boundingBox();
    const start=box.x+box.width*.3,y=box.y+box.height*.7;
    await page.mouse.move(start,y);
    await page.mouse.down();await page.mouse.move(start+50,y+20);await page.mouse.up();
    assert.ok(await page.evaluate(()=>yaw!==home.yaw));
    for(const [width,height] of [[1366,768],[1024,768],[390,844],[360,740]]){
      await page.setViewportSize({width,height});
      await page.waitForTimeout(80);
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),"overflow at "+width);
    }
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({...stats,engine:software?"canvas":"webgl",steps:36,positions:281,detectorChecks,offline:true}));
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
