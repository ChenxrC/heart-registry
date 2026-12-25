// Offline QA. Pass a local artifacts/rca_g_pulse_01 directory, Edge or
// Chromium executable, then optionally --software, --preview, --measure, --focus.
const path = require("node:path");
const fs = require("node:fs");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const folder = path.resolve(process.argv[2]);
const url = pathToFileURL(path.join(folder, "cine.html")).href;
const software = process.argv.includes("--software");

function embedded(name) {
  const raw=fs.readFileSync(path.join(name,"cine.html"),"utf8");
  const start=raw.indexOf(",data=",raw.indexOf("const parts="))+6;
  const line=raw.slice(start,raw.indexOf("\n",start)).trim();
  return JSON.parse(line.slice(0,-1));
}
function checkBaseline(){
  const current=embedded(folder),prior=embedded(path.join(folder,"..","rca_g_forest_01"));
  const rows=JSON.parse(fs.readFileSync(path.join(folder,"results.json"),"utf8")).rows;
  const scores=new Map(rows.map(r=>[r.view+"-"+r.frame,r]));
  assert.equal(scores.size,rows.length,"a source exposure received multiple scores");
  for (const k of ["ids","faces","reference","labels"])
    assert.ok(JSON.stringify(current.mesh[k])===JSON.stringify(prior.mesh[k]),"different reference meshes");
  for(const k of ["unit","delta","strain"])
    assert.ok(JSON.stringify(current.prior[k])===JSON.stringify(prior.mesh[k]),"old surface differs from forest");
  for(const b of current.branches){
    const before=prior.branches.find(x=>x.id===b.id);
    for(const k of ["2","3"])assert.ok(before["p"+k]===b["old"+k],"baseline is not forest projection");
    assert.ok(b.oldXYZ===before.xyz,"old movement differs from forest");
    const unique=new Map();
    for(const [i,pair] of b.evidence.entries()){
      for(const [j,item] of pair.entries()){
        const view=2+j,key=view+"-"+current.frames[i]["s"+view];
        assert.equal(current.frames[i]["s"+view],prior.frames[i]["s"+view]);
        if(unique.has(key))assert.deepEqual(item,unique.get(key),"duplicated exposure differs");
        unique.set(key,item);
        if(b.id!=="M")assert.ok(!item.direct&&item.px===null&&item.ix.length===0,"branch reported direct increment");
        else {
          assert.equal(item.old_px==null,item.px==null,"one-sided comparison");
          assert.equal(scores.has(key),item.px!=null,"mismatch with scored exposure set");
          if(item.px!=null){
            const record=scores.get(key);
            assert.equal(item.kind,record.kind);
            assert.equal(item.n,record.n);
            assert.equal(item.line.reduce((n,piece)=>n+piece.length,0),item.n);
            assert.ok(Math.abs(item.px-record.px.pulse)<1e-6&&Math.abs(item.old_px-record.px.previous)<1e-6,"wrong metric");
            assert.ok(Math.abs(current.frames[i]["t"+view]-record.t)<1e-6,"clock mismatch");
          }
        }
      }
    }
    assert.equal(unique.size,63);
  }
  return scores.size;
}

// Optional local audit. Recreate the visible XA support and evaluate the
// embedded detector polylines. No estimation or mesh solver is invoked.
function checkMeasurements(){
  const {spawnSync}=require("node:child_process");
  const code=String.raw`
import sys,base64,json
from pathlib import Path
import numpy as np
import rca_g_pulse as pulse
out=Path(sys.argv[1])
data=pulse.view._read(out/'cine.html')[1]
b=next(b for b in data['branches'] if b['id']=='M')
cine=out.parent/'rca_g_cine_01'
seen=set()
errors=[]
with np.load(cine/'segments/segments.npz', allow_pickle=False) as seg, np.load(cine/'input/xa.npz', allow_pickle=False) as images:
    for i,r in enumerate(data['frames']):
        for j,v in enumerate((2,3)):
            t=r['s'+str(v)]
            if (v,t) in seen:continue
            seen.add((v,t))
            e=b['evidence'][i][j]
            obs=pulse.trace(v,t,images[f's{v}'][t-1],seg)
            if obs is None:
                assert e['px'] is None and e['old_px'] is None
                continue
            assert e['kind']==obs.kind
            assert len(e['line'])==len(obs.line)
            for a,c in zip(e['line'],obs.line,strict=True):
                np.testing.assert_allclose(pulse.fit.proj.native(np.array(a)),c,atol=2.e-5,rtol=0.)
            for field,score in [('p','px'),('old','old_px')]:
                xy=np.frombuffer(base64.b64decode(b[field+str(v)]),'<f4').reshape(36,-1,2)[i].astype(float)
                measured=pulse.measure(pulse.fit.proj.native(xy),obs)
                errors.append(abs(measured['px']-e[score]))
assert len(seen)==63 and errors and max(errors)<.001,(len(seen),len(errors),max(errors))
print(json.dumps(dict(scores=len(errors),unique=len(seen),maxDetectorDifference=max(errors))))
`;
  const run=spawnSync("python",["-B","-X","utf8","-c",code,folder],{cwd:__dirname,encoding:"utf8"});
  if(run.status!==0)throw Error(run.stderr||String(run.error));
  return JSON.parse(run.stdout);
}
const compared=checkBaseline();
const detectorChecks=process.argv.includes("--measure")?checkMeasurements():null;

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
    await page.goto(url);
    await page.waitForSelector("#stage[data-ready=true]");
    assert.equal(await page.locator("#stage").getAttribute("data-engine"),software?"canvas":"webgl");
    await page.waitForFunction(()=>[...document.querySelectorAll("main img")].every(p=>p.complete&&p.naturalWidth));
    if (process.argv.includes("--preview")){
      await page.screenshot({path:path.join(folder,"preview.png"),fullPage:true});
    }
    if(process.argv.includes("--focus")){
      const focus=await browser.newPage({viewport:{width:1740,height:1160},deviceScaleFactor:1.5,offline:true});
      for(const [step,file] of [[6,"focus6.png"],[9.875,"focus10.png"]]){
        await focus.goto(url+"?step="+step+"&compare=1");
        await focus.waitForSelector("#stage[data-ready=true]");
        await focus.waitForFunction(()=>[...document.querySelectorAll("#pair img")].every(p=>p.complete&&p.naturalWidth));
        assert.equal(await focus.locator('#pair path[stroke="#fff"]').count(),2);
        await focus.locator("#xaPanel").screenshot({path:path.join(folder,file)});
      }
      await focus.close();
    }
    const stats = await page.evaluate(async () => {
      const check = (ok,msg) => {if(!ok)throw Error(msg)};
      check(!playing&&index===40&&selected===main&&!archive,"initial 6");
      check(frames.length===36&&branches.length===7&&organs.length===7,"sample counts");
      check(frames[5].s2===4&&frames[5].s3===6,"step 6");
      check(tubes.every(p=>p.f.length>0),"missing branch surface");
      check(tubes.reduce((n,p)=>n+p.f.length,0)===surface.f.length,"lost surface faces");
      check(Math.abs(visibleRatio([-30,22,270,22])-.8)<1e-8,"crop ratio");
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
      for(const k of [6,9.875,10,14,18,22,26]){
        const btn=$("jump").querySelector('[data-step="'+k+'"]');
        btn.click();check(index===(k-1)*8&&!playing&&btn.dataset.now==="true","jump button");
      }
      let changed=0;
      for(const older of [false,true]){
       $(older?"showOld":"showNew").click();
       check(archive===older&&$("prior").disabled===older,"version switch");

      let last;
      for(let i=0;i<36;i++){
        seek(i*8);deform();ensureSurface();
        const strain=(older?data.prior:mesh).strain;
        if(strain?.length)check(!$("strain").hidden&&$("strain").textContent.includes(strain[i].toFixed(2)),"P95");
        if(last&&surface.v.some((x,j)=>Math.abs(x-last[j])>1e-6))changed++;
        last=surface.v.slice();
        for(let v=2;v<=3;v++){
          const r=frames[i],tile=$("s"+v),f=r["s"+v];
          sets[v-2].add(f);
          check(tile.querySelector("img").src===new URL(data.images[v][f],location.href).href,"backdrop mismatch");
          check(tile.querySelector(".sample span").textContent==="t = "+r[(older?"oldT":"t")+v].toFixed(2),"exposure clock");
          const e=main.evidence[i][v-2];
          const text=tile.querySelector(".metrics");
          check(tile.querySelector(".source").dataset.kind===e.kind,"support type");
          check(text.querySelector(".before").dataset.active===String(older),"version label");
          check(text.querySelector(".after").dataset.active===String(!older),"version label");
          if(e.px==null)check(text.textContent.includes("未计分")&&!/\d/.test(text.textContent),"missing score");
          else {
            check(text.querySelector(".before").textContent.includes(e.old_px.toFixed(2)),"old score");
            check(text.querySelector(".after").textContent.includes(e.px.toFixed(2)),"new score");
            const change=Number((e.px-e.old_px).toFixed(2));
            check(text.querySelector("strong").dataset.sign===(change===0?"equal":change<0?"down":"up"),"change direction");
          }
          const measured=[...tile.querySelectorAll('path[stroke="#46e8f5"]')];
          check(measured.length===e.line.length&&measured.every((p,k)=>p.getAttribute("d")===line(e.line[k])),"XA support");
          const curves=[...tile.querySelectorAll(".overlayHit")].map(e=>e.getAttribute("d"));
          check(curves.length===7,"missing overlay");
          for(const b of branches){
            const field=(older?"old":"p")+v,p=sample(b,field);
            check(p.length===b.n*2&&p.every(Number.isFinite)&&curves.includes(flatLine(p)),"incorrect XY");
            if(i&&frames[i-1]["s"+v]===f){
              check(r["t"+v]===frames[i-1]["t"+v],"two times for one exposure");
              check(p.every((x,j)=>Math.abs(x-b[field][(i-1)*2*b.n+j])<.01),"two projections for one exposure");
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
        if(i%8!==0)check($("strain").hidden,"interpolated strain should be absent");
        const n=surface.v.length,k=Math.floor(i/8),alpha=(i%8)/8;
        for(let j=0;j<n;j+=131){
          const {base}=surface,delta=older?surface.oldDelta:surface.delta;
          const expected=base[j]+(older?data.prior:mesh).unit*((1-alpha)*delta[n*k+j]+alpha*delta[n*Math.min(35,k+1)+j]);
          check(Math.abs(expected-surface.v[j])<1e-6,"fractional vertex");
        }
      }
      }
      $("showNew").click();$("step6").click();check(index===40&&frames[displayStep()].s2===4,"6 anchor");
      $("step10").click();check(index===72&&frames[displayStep()].s2===7,"10 anchor");
      const observation=$("pair").innerHTML;
      $("core").click();draw();
      check(index===71&&displayStep()===9&&$("s2").querySelector("img").alt.includes("7"),"9.875 context");
      check($("pair").innerHTML===observation&&$("projectionInfo").textContent.includes("10"),"interpolated measurement");
      const xy=$("pair").innerHTML;
      $("ref").click();draw();
      check(surface.v.every((x,j)=>x===surface.base[j]),"static mesh");
      check(xy===$("pair").innerHTML,"static CTA changed XA");
      $("ref").click();$("next").click();
      check(index===72,"next acquisition");
      $("prev").click();check(index===64,"previous acquisition");
      for(const b of branches){
        b.select.click();check(selected===b&&$("selection").textContent.includes(b.id),"selection");
        $("ribbon").children[18].click();check(index===144&&!playing,"ribbon");
        if(b!==main)check($("risk").dataset.support==="none"&&$("pair").querySelector(".metrics").textContent.includes("仅联动"),"branch evidence");
        $("isolate").click();check(branches.filter(visible).length===1&&$("pair").querySelectorAll(".overlayHit").length===2,"isolation");
        $("prior").click();
        for(let v=2;v<=3;v++){
          const path=$("s"+v).querySelector('path[stroke="#fff"]');
          check(path&&path.getAttribute("d")===flatLine(sample(b,"old"+v)),"prior overlay");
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
      return {vertices:surface.v.length/3,faces:surface.f.length/3,changed,views:sets.map(s=>s.size),versions:2};
    });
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
    console.log(JSON.stringify({...stats,engine:software?"canvas":"webgl",steps:36,positions:281,compared,detectorChecks,offline:true}));
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
