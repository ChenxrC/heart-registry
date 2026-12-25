// Run offline against the finished file. No network access or pre-existing browser required.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL, fileURLToPath} = require('node:url');
const {chromium} = require('playwright');

(async () => {
  const root = path.resolve(process.argv[2]);
  const browser = await chromium.launch({headless:true, executablePath:process.argv[3] || process.env.EDGE_PATH,
    args:['--disable-background-networking','--disable-sync']});
  try {
    const page = await browser.newPage({offline:true, viewport:{width:1440,height:900}});
    page.setDefaultTimeout(4800);
    const issues = [];
    page.on('pageerror',error=>issues.push(String(error)));
    page.on('request',request=>{if (/^https?:/.test(request.url())) issues.push('external resource')});
    const links = new Set();
    async function resources(){
      await page.evaluate(()=>Promise.all(Array.from(document.images,i=>i.decode())));
      for (const link of await page.locator('a[href]').evaluateAll(as=>as.map(a=>a.href))){
        const url = new URL(link);
        assert.equal(url.protocol, 'file:');
        const file = fileURLToPath(url);
        assert(fs.existsSync(file),file);
        links.add(file);
      }
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'horizontal overflow '+page.url());
    }
    async function snap(file){
      await page.evaluate(()=>document.fonts.ready);
      await page.waitForTimeout(200);
      await page.screenshot({path:path.join(root,file+'.png'),fullPage:true,animations:'disabled'});
    }
    const tab = async name=>{
      await page.locator('.navlinks a[href="#'+name+'"]').click();
      await page.waitForSelector('.navlinks a[href="#'+name+'"][aria-current="page"]');
    };
    await page.goto(pathToFileURL(path.join(root,'index.html')).href);
    await page.waitForSelector('#n9.active');
    await page.waitForSelector('#edges > path',{state:'attached'});
    assert.equal(await page.locator('.node').count(),10);
    assert.equal(await page.locator('#edges > path').count(),13);
    await resources();
    await snap('preview');
    for(let i=1;i<=10;i++){
      await page.locator('#n'+i).click();
      await page.waitForSelector('#n'+i+'.active');
      for(const t of [1,2,0]){
        await page.locator('[data-tab="'+t+'"]').click();
        assert((await page.locator('#stageText').innerText()).length>16);
      }
      await resources();
    }
    await page.locator('.key').first().click();
    assert(await page.locator('.node.faded').count()>0);
    await page.locator('.key').first().click();
    await tab('roles');
    await resources();
    assert.equal(await page.locator('tbody tr').count(),10);
    async function download(id){
      const [dl]=await Promise.all([page.waitForEvent('download'),page.locator(id).click()]);
      const result=JSON.parse(fs.readFileSync(await dl.path(),'utf8'));
      await dl.delete();
      return result;
    }
    assert.equal((await download('#export')).stages.length,10);
    await tab('validation');
    await resources();
    for (const n of [2,3,4]){
      await page.locator('[data-n="'+n+'"]').click();
      assert.equal(await page.locator('#strip>div').count(),n===4?3:2);
    }
    await snap('validation');
    for (const checkbox of await page.locator('#checks input').all()) await checkbox.check();
    assert.match(await page.locator('#progress').innerText(),/4/);
    await download('#protocol');
    await page.locator('[data-n="2"]').click();
    assert.equal(await page.locator('#checks input:checked').count(),0);
    assert.match(await page.locator('#checks').innerText(),/缓冲/);
    await tab('cases');
    await resources();
    await snap('cases');
    if (await page.locator('#others').count()){
      await page.locator('#methods summary').click();
      await page.locator('#others summary').click();
      assert.equal(await page.locator('#candidate img:visible').count(),10);
      await resources();
      await page.locator('#candidate a[href="#validation"]').click();
      await page.waitForSelector('[data-n="3"][aria-pressed="true"]');
    }
    for(const width of [1100,768,390]){
      await page.setViewportSize({width,height:890});
      for(const name of ['flow','roles','validation','cases']){
        await tab(name);
        await resources();
      }
    }
    for(const name of ['cases','validation','roles']){
      await page.goto(pathToFileURL(path.join(root,name+'.html')).href);
      await page.waitForSelector('.navlinks a[href="#'+name+'"][aria-current="page"]');
    }
    await page.setViewportSize({width:1366,height:820});
    for(const previous of ['rca_g_orbit_01','rca_route_01']){
      await page.goto(pathToFileURL(path.join(root,'..',previous,'index.html')).href);
      await page.locator('a[href="../rca_workflow_01/index.html"]').click();
      await page.waitForSelector('#n9.active');
    }
    assert.deepEqual(issues,[]);
    console.log('Workflow OK, 10 steps, 3 strategies, 2 downloads, 4 widths, '+links.size+' files');
  } finally {
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1});
