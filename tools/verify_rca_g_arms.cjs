// Offline branch review. No browser screenshots or image exports.
// node tools/verify_rca_g_arms.cjs <output folder> <Edge executable> [--software]
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const software=process.argv.includes("--software");
const folder=path.resolve(process.argv[2]);
const url=pathToFileURL(path.join(folder,"cine.html")).href;
(async()=>{
  const browser=await chromium.launch({
    headless:true,executablePath:process.argv[3],
    args:["--disable-background-networking","--disable-sync",...(software?["--disable-webgl"]:[])]
  });
  try{
    const page=await browser.newPage({viewport:{width:1366,height:768},offline:true});
    page.setDefaultTimeout(12000);
    const errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
    page.on('request',r=>{if(!/^(file:|blob:|about:|data:)/.test(r.url()))errors.push('external request')});
    await page.goto(url+'?step=20');
    await page.waitForSelector('#stage[data-ready=true]');
    assert.equal(await page.locator('#stage').getAttribute('data-engine'),software?'canvas':'webgl');
    const branchesStats=await page.evaluate(async()=>{
      const check=(condition,msg)=>{if(!condition)throw Error(msg)};
      check(index===152&&!playing,'direct step');
      check(frames.length===281&&branches.length>0,'candidate count');
      check(frames[index].s2===13&&frames[index].s3===20,'core anchor');
      check(visibleRatio([-4,4,-3,8])===0&&visibleRatio([10,11,21,88])===1,'clip rejection');
      check(Math.abs(visibleRatio([-30,22,270,22])-.8)<1e-10,'clip intersection');
      const ss=[new Set(),new Set()];
      // Three-dimensional/model XY attachment and all individual projected traces.
      for(let i=0;i<frames.length;i++){
        const r=frames[i];
        seek(i);
        for(let v=2;v<=3;v++){
          const frame=Math.round(r['s'+v]);
          ss[v-2].add(frame);
          const tile=$('s'+v);
          check(tile.querySelector('img').src===new URL(data.images[v][frame],document.baseURI).href,'XA backdrop');
          const overlays=[...tile.querySelectorAll('path.overlayHit')];
          check(overlays.length===branches.length,'projected track count');
          const plot=overlays.map(e=>e.getAttribute('d'));
          for(const b of branches){
            const p=sample(b,2,'p'+v);
            check(plot.includes(flatLine(p)),'projection '+b.id);
            check(Math.hypot(...subtract([p[0],p[1]],r['p'+v][b.root]))<.1,'root XY');
          }
        }
        for(const b of branches){
          const root=data.centers[b.root].map((x,j)=>x+r.delta[3*b.root+j]);
          check(Math.hypot(...subtract(root,point(sample(b,3,'xyz'),0)))*scaleMm<.05,'root XYZ');
        }
      }
      check(ss[0].size===27&&ss[1].size===36,'coverage');
      const verifyTube=(b,line)=>{
        const p=b.tube,v=p.v;
        check(v.every(Number.isFinite),'finite tube');
        if(p.mesh)check(p.mesh.geometry.attributes.position.array.every((x,i)=>x===v[i]),'WebGL upload');
        for(let i=0;i<b.n;i++){
          const c=point(line,i),mean=[0,0,0];
          for(let j=0;j<sides;j++){
            const xyz=point(v,i*sides+j);
            for(let k=0;k<3;k++)mean[k]+=xyz[k]/sides;
            const radius=Math.hypot(...subtract(xyz,c))*scaleMm;
            check(Math.abs(radius-b.radius)<.0001,'display radius')
          }
          check(Math.hypot(...subtract(c,mean))<1e-6,'ring center')
        }
      };
      for(const i of [0,5,72,152,153,271,280]){
        seek(i);draw();
        for(const b of branches)verifyTube(b,sample(b,3,'xyz'));
        const r=frames[i];
        for(const p of organs){
          for(let k=0;k<p.v.length;k++){
            let val=p.base[k]+r.weights[0]*p.modes[0][k]+r.weights[1]*p.modes[1][k]+r.organShift[k%3];
            for(let m=0;m<15;m++)val+=p.fields[m][k]*r.elastic[m];
            check(Math.abs(val-p.v[k])<1.e-6,'elastic organ')
          }
        }
      }
      const xy=$('pair').innerHTML;
      $('ref').click();draw();
      for(const b of branches)verifyTube(b,b.reference);
      for(const p of parts)check(p.v.every((x,j)=>x===p.base[j]),'static CTA restoration');
      check(xy===$('pair').innerHTML,'static CTA projection');
      $('ref').click();
      for(const b of branches){
        b.select.click();draw();check(selected===b,'selection');
        check($('selection').textContent.includes(b.id),'caption');
        $('review').click();
        check(index===8*(b.review-1)&&!playing,'review step');
        $('isolate').click();check(branches.filter(visible).length===1,'isolation');
        check($('pair').querySelectorAll('path.overlayHit').length===2,'isolated projections');
        $('showAll').click();b.box.click();
        check(!visible(b)&&$('pair').querySelectorAll('path.overlayHit').length===2*(branches.length-1),'hide track');
        b.box.click();check(visible(b),'restore track');
        $('evidenceImage').click();
        const im=$('evidence').querySelector('img');
        await im.decode();
        check(im.src.endsWith(b.image)&&im.naturalWidth>0,'CTA image');
        $('close').click();
      }
      $('raw').click();check($('pair').querySelectorAll('svg path').length===0,'raw only');$('raw').click();
      const projection=$('pair').innerHTML;
      for(const k of ['focus','full','heart','home']){$(k).click();draw()}
      check(projection===$('pair').innerHTML,'3D-only camera change');
      return branches.map(b=>[b.id,b.n,b.review]);
    });
    console.log('Verified all 281 samples and 63 previews with '+(software?'Canvas':'WebGL')+'.',branchesStats);
    for(const [width,height] of [[1920,1080],[1600,900],[1400,840],[1366,768],[1280,720],[1024,768],[820,920],[768,1024],[450,810],[360,800],[320,720]]){
      await page.setViewportSize({width,height});
      const w=await page.evaluate(()=>document.documentElement.scrollWidth);
      assert.equal(width,w,'layout at '+width)
    }
    await page.setViewportSize({width:1366,height:768});
    const last=branchesStats.at(-1);
    await page.goto(url+'?branch='+encodeURIComponent(last[0])+'&step=12');
    await page.waitForSelector('#stage[data-ready=true]');
    assert.equal(await page.locator('#stage').getAttribute('data-selected'),last[0]);
    await page.click('#play');
    await page.waitForFunction(()=>index>88);
    await page.click('#play');
    await page.click('#core');
    await page.waitForFunction(()=>stage.dataset.index==='152');
    await page.goto(url+'?branch=D1&step=20&right=1');
    await page.waitForSelector('#stage[data-ready=true]');
    const checkedShift=await page.evaluate(async()=>{
      const check=(test,msg)=>{if(!test)throw Error(msg)};
      check(index===152 && selected.id==='D1' && !playing,'distal deep link');
      if(!data.shifted){
        check($('right').hidden&&!active('right'),'legacy preview');
        return false
      }
      check(!$('right').hidden&&active('right'),'shifted deep link');
      const px=240/388,x=54*px,top=98*px-.5,bottom=358*px-.5;
      const near=(a,b)=>Math.abs(a-b)<1e-5;
      // Inputs are original preview coordinates. The revealed strip is
      // available only over the central interval [top,bottom).
      for(const [xy,ratio] of [
        [[0,120,30,120],0],[[0,120,60,120],(60.5-x)/60],[[240,100,265,100],1],
        [[240,4,265,4],0],[[240,230,265,230],0],[[239.5,0,239.5,240],(bottom-top)/240],
        [[240,top,265,top],1],[[240,bottom,265,bottom],0],[[230,3,249,3],.5],
        [[245,0,245,240],(bottom-top)/240]
      ])check(near(visibleRatio(xy,true),ratio),'masked length');
      const seen=new Map();
      $('detected').click();
      const validate=(v,r)=>{
        const tile=$('s'+v),n=Math.round(r['s'+v]);
        const image=tile.querySelector('img');
        check(image.src===new URL(data.shifted[v][n],document.baseURI).href,'shifted XA');
        if(!seen.has(image.src)){
          const img=new Image();img.src=image.src;seen.set(img.src,img)
        }
        const polygon=tile.querySelector('clipPath polygon');
        const crop=tile.querySelector('g[clip-path]'),g=crop.querySelector('g[transform]');
        check(crop.getAttribute('clip-path')==='url(#'+polygon.parentElement.id+')','corner mask');
        const tr=g.transform.baseVal.getItem(0).matrix;
        check(near(tr.e,-x)&&tr.f===0,'horizontal shift');
        const paths=g.querySelectorAll('.overlayHit');
        check(paths.length===branches.length,'shifted candidate count');
        check(tile.querySelectorAll('path').length===g.querySelectorAll('path').length,'all paths shifted');
        const p=sample(selected,2,'p'+v);
        check(paths[paths.length-1].getAttribute('d')===flatLine(p),'shifted selected trace');
        check(tile.querySelector('output').dataset.empty===String(visibleRatio(p,true)===0),'shifted readout')
      };
      for(let i=0;i<frames.length;i++){
        seek(i);
        for(const v of [2,3])validate(v,frames[i]);
      }
      check(seen.size===63,'shifted coverage');
      await Promise.all([...seen.values()].map(img=>img.decode()));
      check([...seen.values()].every(img=>img.naturalWidth===240&&img.naturalHeight===240),'preview grid');
      jump(152);
      const originalDetail=$('detail').textContent;
      const residuals=()=>[...document.querySelectorAll('.readout span')].map(e=>e.textContent).join();
      const old=residuals();
      check($('s2').querySelector('output').dataset.empty==='false','distal revealed');
      $('right').click();
      check(!active('right')&&!$('pair').querySelector('clipPath'),'restore preview');
      check($('s2').querySelector('output').dataset.empty==='true','distal outside old S2');
      check(old===residuals()&&originalDetail===$('detail').textContent,'unchanged fit statistics');
      $('right').click();$('raw').click();
      check(!$('pair').querySelector('svg *'),'shifted raw mode');
      $('raw').click();
      return true
    });
    if(checkedShift)console.log('Passed shifted crop, masked line lengths and 63 same-frame previews.');
    assert.deepEqual(errors,[]);
    console.log('Passed 11 viewport checks, deep links, playback and selection.');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
