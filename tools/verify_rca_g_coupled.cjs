// Offline integration check on an actual G cine. No image or geometry exports.
// node tools/verify_rca_g_coupled.cjs <folder> <browser executable> [--software]
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL, fileURLToPath} = require('node:url');
const {chromium} = require('playwright');

async function verify(page, folder) {
  const source = path.join(folder, 'cine.html');
  const html = fs.readFileSync(source, 'utf8').replaceAll('\r','');
  const token = ',data={"frames":';
  assert.ok(html.includes(token));
  const start = html.indexOf(token) + ',data='.length;
  const data = JSON.parse(html.slice(start, html.indexOf(';\nconst frames=', start)));
  const {clips, frames, best} = data;
  assert.ok(data.packingBoundMm>=0&&data.packingBoundMm<.005,'Recheck quantisation');
  const observed={'2':new Map(),'3':new Map()};
  if(clips[2])for(const row of frames.slice(clips[2].start)){
    for(const v of ['2','3'])if(row['measured'+v]){
      const line=row['c'+v].map(pts=>'M'+pts.map(p=>p.join(',')).join('L')).join(' ');
      const t=row['s'+v];
      if(observed[v].has(t))assert.ok(line===observed[v].get(t),'Inconsistent per-image path');
      observed[v].set(t,line);
    }
  }
  const clipFor = i=>clips.findIndex(c=>i>=c.start && i<=c.end);
  const $ = id=>page.locator('#'+id);
  const step = async i=>{
    await page.waitForFunction(n=>document.getElementById('stage').dataset.frame===String(n), i);
    const current = await page.evaluate(()=>Number(document.getElementById('time').value));
    assert.equal(current, i);
    const f=frames[i];
    assert.equal(await $('kind').innerText(), f.measured?'实帧对':f.measured2&&f.measured3?'双实帧':f.measured2?'S2 实拍':f.measured3?'S3 实拍':'插值位置');
    assert.equal(await $('clip').inputValue(), String(clipFor(i)));
    for(const v of ['2','3']){
      const row=frames[i], result=row['e'+v], frame=row['s'+v], node=$('s'+v);
      const image=node.locator('img');
      await image.evaluate(im=>im.decode());
      assert.equal(await image.evaluate(im=>im.naturalWidth),240);
      const numbers=Object.keys(data.images[v]).map(Number);
      const nearest=numbers.reduce((a,b)=>Math.abs(a-frame)<Math.abs(b-frame)?a:b);
      if(!row['measured'+v])assert.equal(result,null);
      assert.ok((await node.locator('.sample span').innerText()).startsWith(row['measured'+v]?'实拍 ':'插值 '));
      assert.equal(await node.locator('.readout span').innerText(),'底图 '+nearest+' 帧');
      if(clipFor(i)>=2){
        assert.ok(await node.locator('.detected').getAttribute('d')===observed[v].get(nearest),'Wrong or unverified XA path');
        if(!observed[v].get(nearest))assert.equal(result,null);
      }
      assert.equal(await node.locator('.readout strong').innerText(),
                   result==null?'未计分':'残差 '+result.toFixed(2)+' px');
      assert.equal(await node.locator('.forks circle').count(),row['f'+v].length);
      const ref=row['q'+v]??data['q'+v];
      const expectedRef=ref.length?'M'+ref.map(p=>p.join(',')).join('L'):'';
      assert.ok((await node.locator('.reference').getAttribute('d'))===expectedRef,'Incorrect static reference');
      assert.equal(await node.locator('.projected').evaluate(p=>p.getTotalLength()>0),row['p'+v].length>=2);
    }
  };
  const seek=async i=>{
    await $('time').evaluate((el,n)=>{el.value=n;el.dispatchEvent(new Event('input'))},i);
    await step(i);
  };
  await page.goto(pathToFileURL(source).href);
  await page.locator('#stage[data-ready=true] canvas').waitFor();
  if(clips[4]){
    assert.equal(await $('clip').inputValue(),'4');
    assert.equal(await $('play').getAttribute('aria-pressed'),'true');
    await $('play').click();
    await $('best').click();
  }
  await step(best);
  for(const i of [0,frames.length-1,best]){
    await page.evaluate(n=>location.hash='tick='+n,i);
    await step(i);
  }
  await page.evaluate(()=>location.hash='tick=invalid');
  await step(best);
  const annotated=frames.findIndex((f,i)=>clipFor(i)===clipFor(best) && (f.f2.length||f.f3.length));
  if(annotated>=0)await seek(annotated);
  assert.equal(await $('speed').inputValue(),'.25');
  assert.ok(await $('ghost').locator('path').first().evaluate(p=>p.getTotalLength()>0));
  const engine=await $('stage').getAttribute('data-engine');
  assert.equal(engine, process.argv.includes('--software')?'canvas':'webgl');
  for (const link of ['static','report','all']){
    const target=fileURLToPath(await $(link).evaluate(a=>a.href));
    if(link!=='static' && process.argv.includes('--staging')) continue;
    assert.ok(fs.existsSync(target),link+' target missing');
  }
  for(const control of ['ref','project','detect','forks','raw','xray','focus','organs']){
    if(!await $(control).isVisible()||await $(control).isDisabled())continue;
    const pressed=await $(control).getAttribute('aria-pressed');
    await $(control).click();
    assert.notEqual(await $(control).getAttribute('aria-pressed'),pressed);
    if(control==='raw')assert.ok(await page.locator('#s2 .viewport svg').isHidden());
    await $(control).click();
  }
  await $('zoomIn').click();
  assert.equal(await $('scale').innerText(),'120%');
  await $('reset').click();
  assert.equal(await $('scale').innerText(),'100%');
  await $('speed').selectOption('2');
  let changed=false;
  for(const [id,clip] of clips.entries()){
    if(clips.length>1)await $('clip').selectOption(String(id));
    await seek(clip.start);
    assert.ok(await $('prev').isDisabled());
    for(const v of ['2','3']){
      const marked=frames.slice(clip.start,clip.end+1).filter(r=>r['measured'+v]).length;
      assert.equal(await page.locator('#ticks .t'+v).count(),marked);
    }
    const first=await page.locator('#stage canvas').screenshot();
    await $('next').click();
    await step(clip.start+1);
    await $('prev').click();
    await step(clip.start);
    if(await $('anchor').isVisible()){
      await $('anchor').click();
      const next=frames.findIndex((f,i)=>i>clip.start && i<=clip.end && (id===4?(i-clip.start)%8===0:id>=2?f['measured'+id]:f.measured2||f.measured3));
      await step(next<0?clip.start:next);
    }
    await seek(clip.end);
    assert.ok(await $('next').isDisabled());
    changed ||= !first.equals(await page.locator('#stage canvas').screenshot());
    await $('play').click();
    await page.waitForFunction(end=>+document.getElementById('time').value!==end,clip.end);
    await $('play').click();
    assert.equal(await $('play').getAttribute('aria-pressed'),'false');
    assert.equal(clipFor(+await $('time').inputValue()),id);
    await $('best').click();
    await step(best);
  }
  assert.ok(changed,'No motion seen on the 3-D canvas');
  for(const side of [2,3]){
    const clip=clips[side];if(!clip)continue;
    const n=side===2?27:36;
    const sideFrames=frames.slice(clip.start,clip.end+1);
    const integers=sideFrames.filter(f=>f['measured'+side]).map(f=>f['s'+side]);
    assert.deepEqual(integers,Array.from({length:n},(_,i)=>i+1));
    for(const k of [1,Math.ceil(n/2),n]){
      await page.goto(pathToFileURL(source).href+'?clip='+side+'&frame='+k);
      await page.locator('#stage[data-ready=true] canvas').waitFor();
      const index=sideFrames.findIndex(f=>f['s'+side]===k);
      assert.ok(index>=0);
      await step(index+clip.start);
      assert.equal(await $('play').getAttribute('aria-pressed'),'false');
      assert.equal(await $('signal').textContent(),frames[index+clip.start].status);
    }
  }
  if(clips[4]){
    const {start,end}=clips[4];
    const n=1+(end-start)/8;
    assert.ok(Number.isInteger(n));
    for(const side of [2,3]){
      const seen=new Set();
      for(let j=start;j<=end;j+=8)seen.add(frames[j]['s'+side]);
      assert.deepEqual([...seen],Array.from({length:side===2?27:36},(_,i)=>i+1));
    }
    for(const k of [1,Math.ceil(n/2),n]){
      await page.goto(pathToFileURL(source).href+'?clip=4&frame='+k);
      await page.locator('#stage[data-ready=true] canvas').waitFor();
      await step(start+(k-1)*8);
      assert.equal(await $('play').getAttribute('aria-pressed'),'false');
      assert.equal(await $('counter').textContent(),'配对步 '+k+' / '+n);
      assert.ok((await $('fitNote').textContent()).includes('无统一时间轴'));
    }
    // Check all integer steps and every half-step, including repeated weak frames.
    const bad=await page.evaluate(({start,end,expected})=>{
      const slider=document.getElementById('time');
      for(let j=start;j<=end;j+=4){
        slider.value=j;slider.dispatchEvent(new Event('input'));
        for(const v of ['2','3']){
          const figure=document.getElementById('s'+v);
          const n=+figure.querySelector('.readout span').textContent.match(/\d+/)[0];
          const d=figure.querySelector('.detected').getAttribute('d');
          if(d!==expected[v][n])return 'path '+v+' '+n;
          if((!d||(j-start)%8)&&figure.querySelector('strong').textContent!=='未计分')return 'score '+v+' '+n;
        }
      }
      return null;
    },{start,end,expected:{2:Object.fromEntries(observed[2]),3:Object.fromEntries(observed[3])}});
    assert.equal(bad,null);
  }
  await page.goto(pathToFileURL(source).href+'#tick=0');
  await page.reload();
  await page.locator('#stage[data-ready=true] canvas').waitFor();
  await step(0);
  const layouts=[[1920,1080],[1366,768],[1280,720],[1024,768],[912,650],
                 [850,1180],[768,1024],[430,932],[360,780],[320,568]];
  for(const [width,height] of layouts) {
    await page.setViewportSize({width,height});
    await page.waitForFunction(w=>innerWidth===w,width);
    const [x,y,j,w,h]=await page.evaluate(()=>{
      const box=id=>document.querySelector(id).getBoundingClientRect();
      return [document.documentElement.scrollWidth-innerWidth,document.documentElement.scrollHeight-innerHeight,
              box('#s2').right-box('#s3').left,box('#s3 .viewport').width,box('#stage canvas').height];
    });
    assert.ok(x<=1 && (width<=850 || y<=2) && j<0 && w>=100 && h>=200,
              'Layout at '+width+' by '+[x,y,j,w,h]);
  }
  // Instrument a second copy in browser memory only. Check all drawn vertices
  // against the supplied modes, including restoration and independent freezing.
  await page.setViewportSize({width:1366,height:768});
  await page.setContent(html.replace('start().catch(error=>', 'window.inspectG=()=>({parts,original});start().catch(error=>'));
  await page.locator('#stage[data-ready=true] canvas').waitFor();
  await step(0);
  const check=async (mode,idx,locked=null,layout='whole',transfer=true)=>{
    const ref=mode!=='joint';
    if(ref){layout='fixed';transfer=false}
    await page.waitForFunction(({mode,idx,locked,layout,transfer})=>{
      const s=document.getElementById('stage').dataset;
      return s.phase===mode && +s.frame===idx && s.frozen===String(locked!==null)
        &&s.layout===layout && s.transfer===String(transfer);
    },{mode,idx,locked,layout,transfer});
    const weights=ref?[+(mode==='45'),+(mode==='69')]:frames[locked??idx].weights;
    const mix=await page.locator('#mixture output').allTextContents();
    assert.deepEqual(mix,[weights[0],1-weights[0]-weights[1],weights[1]].map(x=>(Math.abs(x)<.005?0:x).toFixed(2)));
    const shift=ref?[0,0,0]:frames[locked??idx].organShift;
    const coeff=frames[locked??idx].elastic;
    const current=frames[idx].organShift;
    assert.equal(await $('elasticMetric').innerText(),ref?'—':frames[locked??idx].elasticP95.toFixed(2)+' mm');
    const delta=ref?(mode==='57'?[0,0,0]:data.rcaModes[mode==='45'?0:1]):frames[idx].delta;
    const valid=await page.evaluate(({weights,shift,current,delta,ring,coeff,layout,transfer})=>{
      const {parts,original}=window.inspectG();
      const gain=layout==='demo'?3:1,remove=layout==='demo'||layout==='local';
      return parts.every(p=>{
        const gl=document.getElementById('stage').dataset.engine==='webgl';
        const pos=gl?p.mesh.geometry.attributes.position.array:p.v;
        const n=gl?p.mesh.geometry.attributes.normal.array:p.normals;
        if(!n.every(Number.isFinite))return false;
        return pos.every((x,i)=>{
          if(p.id!==8){
            const body=weights[0]*p.modes[0][i]+weights[1]*p.modes[1][i];
            const effect=transfer?coeff.reduce((q,c,k)=>q+c*p.fields[k][i],0):0;
            return x===Math.fround(p.base[i]+gain*(body+effect)+(remove?0:shift[i%3]));
          }
          const k=delta.length===3?i%3:delta.length===pos.length?i:3*ring[Math.floor(i/3)]+i%3;
          return x===Math.fround(original[i]+gain*(delta[k]-(remove?current[i%3]:0)));
        });
      });
    },{weights,shift,current,delta,ring:data.ring,layout,transfer,coeff});
    assert.ok(valid,'Unexpected organ or RCA vertices for '+mode);
  };
  await check('joint',0);
  const projections=()=>page.locator('.viewport svg').evaluateAll(gs=>gs.map(g=>g.outerHTML).join());
  const base=await projections();
  for (const layout of ['local','demo','whole']){
    await $(layout).click();
    await check('joint',0,null,layout);
    await $('before').click();
    await check('joint',0,null,layout,false);
    assert.ok(await projections()===base,'Projection changed in elastic comparison');
    await $('after').click();
    await check('joint',0,null,layout);
    assert.ok(await projections()===base,'Projection changed in display-only mode');
  }
  await $('probe').click();
  await page.waitForFunction(()=>document.querySelector('#stage').dataset.probes==='true');
  assert.equal(await $('probes').locator('path').count(),data.wallProbes.length);
  await $('probe').click();
  await $('freeze').click();
  await seek(clips[0].end);
  await check('joint',clips[0].end,0);
  await $('freeze').click();
  await check('joint',clips[0].end);
  for(const phase of ['45','57','69','57']){
    await $('cta'+phase).click();
    assert.ok(await $('freeze').isDisabled());
    await check(phase,clips[0].end);
    await seek(0);
    await check(phase,0);
    await seek(clips[0].end);
  }
  await $('joint').click();
  await check('joint',clips[0].end);
  await $('best').click();
  await check('joint',best);
  console.log('Coupled motion verified with '+engine+' across '+clips.length+' clips, '+layouts.length+' viewports and all mesh vertices, maximum mode packing bound '+data.packingBoundMm+' mm.');
}

(async()=>{
  const args=['--disable-background-networking','--disable-sync'];
  if(process.argv.includes('--software'))args.push('--disable-webgl');
  const browser=await chromium.launch({headless:true,executablePath:process.argv[3],args});
  try{
    const page=await browser.newPage({offline:true,viewport:{width:1366,height:768}});
    const errors=[];
    page.setDefaultTimeout(12000);
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(!/^(file|about|blob):/.test(r.url()))errors.push('non-local request')});
    await verify(page,path.resolve(process.argv[2]));
    assert.deepEqual(errors,[]);
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
