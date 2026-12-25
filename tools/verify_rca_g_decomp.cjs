// node tools/verify_rca_g_decomp.cjs ../artifacts/rca_g_decomp_01 "$env:EDGE_PATH"
// Reads only offline display files. Writes a single local preview, no image sequence.
const {chromium}=require('playwright');
const path=require('node:path');
const fs=require('node:fs');
const {pathToFileURL,fileURLToPath}=require('node:url');
const assert=require('node:assert/strict');
const folder=path.resolve(process.argv[2]);
const url=pathToFileURL(path.join(folder,'index.html')).href;
(async()=>{
  const browser=await chromium.launch({
    executablePath:process.argv[3]||process.env.EDGE_PATH,
    headless:true,args:['--disable-background-networking','--disable-sync']
  });
  try {
    const page=await browser.newPage({offline:true,viewport:{width:1366,height:768}});
    page.setDefaultTimeout(9000);
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
    page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push('non-local resource')});
    await page.goto(url);
    await page.waitForSelector('#s3 img');
    const counts=await page.evaluate(async()=>{
      const check=(yes,msg)=>{if(!yes)throw Error(msg)};
      const node=id=>document.getElementById(id);
      const image=tile=>tile.querySelector('img');
      const D=JSON.parse(node('data').textContent);
      const screens=[node('s2'),node('s3')];
      const slider=node('step');
      const selected=id=>{
        if(D.order.indexOf(id)<6){
          document.querySelector('[data-model="'+id+'"]').click();
        }else{
          node('subsets').value=id;
          node('subsets').dispatchEvent(new Event('change'));
        }
      };
      check(slider.value==='15'&&D.steps.length===36&&D.order.length===9,'initial state');
      check(node('rows').rows.length===9,'fitted table');
      if(D.synthetic)check(node('simulationRows').rows.length===5,'synthetic table');
      for(const name of ['rigid','rigid_phase','joint']){
        document.querySelector('[data-test="'+name+'"]').click();
        const rows=node('trialRows').rows;
        check(rows.length===3,'sensitivity settings');
        for(const [j,scale] of ['1','2','4'].entries()){
          const test=D.scales[scale][name];
          const values=[test.mixed.rms,test.mixed_async.rms,test.source_mean_px,test.target_mean_px,test.fork_mean_px];
          check(values.every((n,k)=>rows[j].cells[k+1].textContent===n.toFixed(3)),'sensitivity numbers');
        }
      }
      const trace=(screen,id)=>screen.querySelector('polyline[data-layer="'+id+'"]');
      const seen=[new Set(),new Set()];
      const ok=[new Set(),new Set()];
      let projections=0,dual=0;
      for(const [i,row] of D.steps.entries()){
        slider.value=String(i+1);
        slider.dispatchEvent(new Event('input'));
        check(slider.value===String(i+1),'wrong step');
        check(node('quality').children[i].getAttribute('aria-current')==='step','current step');
        for(const [j,impact] of row.impacts.entries()){
          const cells=node('impactRows').rows[j].cells;
          check(cells.length===5,'impact row');
          if(!impact)check(cells[4].textContent==='—','weak step gain');
          else{
            const expected=row.models.fixed.px[j]-row.models.joint.px[j];
            const gain=Number(cells[4].textContent.replace('−','-'));
            check(Math.abs(gain-expected)<.001,'signed impact');
          }
        }
        await Promise.all(screens.map(e=>image(e).decode()));
        if(row.obs.every(Boolean))dual++;
        for(const id of D.order){
          selected(id);
          const data=row.models[id];
          for(const [j,screen] of screens.entries()){
            const pic=image(screen), t=row.pair[j];
            seen[j].add(t);
            check(pic.src.endsWith('/images/s'+(j+2)+'_'+t+'.png'),'wrong image');
            check(pic.naturalWidth===240&&pic.naturalHeight===240,'wrong preview grid');
            const p=trace(screen,'model');
            check(p&&p.points.numberOfItems===193,'projection point count');
            check(p.getAttribute('points')===data.p[j].map(r=>r.join(',')).join(' '),'projection mismatch');
            projections++;
            const obs=trace(screen,'trace'),value=screen.querySelector('.current b').textContent;
            if(row.obs[j]){
              ok[j].add(t);
              check(obs&&obs.getAttribute('points')===row.obs[j].map(r=>r.join(',')).join(' '),'XA line mismatch');
              check(value===data.px[j].toFixed(2),'exposure metric');
            }else check(!obs&&value==='—','weak frame without trace');
          }
        }
      }
      check(dual===14&&ok[0].size===10&&ok[1].size===17,'usable count');
      check(seen[0].size===27&&seen[1].size===36,'view count');
      selected('joint');node('focusStep').click();
      node('base').click();
      check(screens.every(e=>!!trace(e,'base')),'old overlay');
      node('raw').click();
      check(screens.every(e=>!e.querySelector('polyline')),'raw');
      node('raw').click();
      node('trace').click();node('model').click();
      check(screens.every(e=>!trace(e,'trace')&&!trace(e,'model')&&trace(e,'base')),'layers');
      node('trace').click();node('model').click();node('base').click();
      node('next').click();check(slider.value==='16','next');
      node('prev').click();check(slider.value==='15','previous');
      node('quality').firstElementChild.click();check(slider.value==='1'&&node('prev').disabled,'first step');
      node('rate').value='6';node('play').click();
      await new Promise(done=>setTimeout(done,390));node('play').click();
      check(Number(slider.value)>1&&node('play').getAttribute('aria-pressed')==='false','play/pause');
      node('row-local').querySelector('button').click();
      check(node('row-local').classList.contains('chosen'),'table');
      return {projections,dual,frames:seen.map(e=>e.size),scored:ok.map(e=>e.size)};
    });
    assert.equal(counts.projections,648);
    console.log(JSON.stringify(counts));
    await page.goto(url+'?step=16&model=rigid_phase');
    assert.equal(await page.locator('#step').inputValue(),'16');
    assert.equal(await page.locator('#subsets').inputValue(),'rigid_phase');
    await page.keyboard.press('ArrowLeft');
    assert.equal(await page.locator('#step').inputValue(),'15');
    await page.keyboard.press('ArrowRight');
    assert.equal(await page.locator('#step').inputValue(),'16');
    const links=await page.locator('a').evaluateAll(items=>items.map(a=>a.href));
    for(const href of links)assert(fs.existsSync(fileURLToPath(href)),href);
    await page.goto(url);
    for(const [width,height] of [[320,720],[390,844],[600,780],[768,1024],[920,800],[1001,768],[1024,768],[1152,720],[1280,720],[1500,960],[1920,1080],[1366,768]]){
      await page.setViewportSize({width,height});
      const check=await page.evaluate(async()=>{
        await document.fonts.ready;
        await Promise.all(Array.from(document.images,m=>m.decode()));
        const box=el=>el.getBoundingClientRect();
        const pairs=[...document.querySelectorAll('.viewport')].map(box);
        const clipped=[...document.querySelectorAll('#review button,#review select,.levels div,.meter,.stat,article,aside,.readout')]
          .filter(el=>el.clientWidth+2<el.scrollWidth&&el.id!=='subsets'&&!el.closest('#quality')).map(el=>el.id||el.className||el.tagName);
        return {width:document.documentElement.scrollWidth,bottom:Math.ceil(box(document.querySelector('#review')).bottom),
          pairGap:pairs[1].left-pairs[0].right,clipped};
      });
      assert.equal(check.width,width,'horizontal overflow at '+width);
      assert(check.pairGap>0,'overlapping XA views');
      assert.deepEqual(check.clipped,[],'clipped items at '+width+JSON.stringify(check.clipped));
      if(width>=1152)assert(check.bottom<=height,'main panel at '+width+' is '+check.bottom);
    }
    assert.deepEqual(errors,[]);
    await page.screenshot({path:path.join(folder,'preview.png'),animations:'disabled'});
    console.log('Offline controls, 12 sizes and local preview passed.');
  }finally{await browser.close()}
})().catch(error=>{console.error(error);process.exitCode=1});
