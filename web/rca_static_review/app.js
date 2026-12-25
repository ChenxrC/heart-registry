'use strict';
const $=id=>document.getElementById(id);
const colors=['#ffab39','#42ddff'],names={branches:'侧支',pair:'同角度骨点',bone:'跨角度骨点'};
const labels={same:'已确认',different:'不对应',unclear:'看不清 / 不确定',pending:'待判断'};
let g='A',k='branches',s=1,j=0,a=0,part=0,dirty=false,historyRows=[],panels=[],frames={},data,painting=0,blend=.45;
const batch=()=>frames[g],rows=()=>Review.items(data,g,k,s),row=()=>rows()[j];
const current=()=>k==='branches'?row().points[a][part]:row().points[a];
const viewCount=()=>k==='pair'?2:3;
const checked=(el,v)=>el.setAttribute('aria-pressed',String(v));
const groupRows=()=>Review.all(data).filter(r=>r.g===g);
const draft=()=>Review.all(data).filter(r=>r.state==='draft');
const points=(r,i)=>k==='branches'?r.points[i]:[r.points[i]];
function load(encoded){
  const img=new Image();img.src='data:image/png;base64,'+encoded;
  return img.decode().then(()=>{
    if(img.width!==240||img.height!==240)throw new Error('Preview size');
    const canvas=document.createElement('canvas');canvas.width=canvas.height=240;
    canvas.getContext('2d').drawImage(img,0,0);return canvas;
  });
}
function highpass(base){
  const temp=document.createElement('canvas');temp.width=temp.height=240;
  const ctx=temp.getContext('2d',{willReadFrequently:true});
  ctx.filter='blur(6px)';ctx.drawImage(base,0,0);ctx.filter='none';
  const low=ctx.getImageData(0,0,240,240).data;
  ctx.drawImage(base,0,0);const buf=ctx.getImageData(0,0,240,240);
  for(let i=0;i<low.length;i+=4){
    const val=buf.data[i],q=(val-125)*.66+134+1.7*(val-low[i]);
    buf.data[i]=buf.data[i+1]=buf.data[i+2]=q;
  }
  ctx.putImageData(buf,0,0);return temp;
}
async function init(){
  if(!window.AUDIT||!window.RCA_GEOMETRY||!window.DUAL||window.RCA_BONE?.schema!=='xa-bone-preview-v1')
    throw new Error('Source incomplete');
  for(const lab of ['A','B']){
    const views=window.DUAL.groups.find(b=>b.label===lab).views.slice().sort((l,r)=>l.series-r.series);
    frames[lab]=await Promise.all(views.map(async v=>{
      const [key]=Object.entries(window.RCA_GEOMETRY.groups[lab]).find(([,c])=>c.series===v.series&&c.frame===v.frame);
      const xa=await load(window.AUDIT.images[key]),ct=await load(window.RCA_BONE.groups[lab][v.series]);
      return {series:v.series,frame:v.frame,xa,ct,enhanced:highpass(xa),fixed:[v.p1,v.p2].map(p=>p.map(x=>(x-61.5)/388))};
    }));
  }
  data=Review.create(frames);
  setup();navigate('A','branches',1,0);
  $('workspace').dataset.ready='true';
}
function snapshot(){
  historyRows.push({g,k,s,j,a,part,r:structuredClone(row())});
  if(historyRows.length>120)historyRows.shift();
}
function change(){
  dirty=true;$('saveState').textContent='修改仅在内存中 · 尚未导出';refresh();
}
function firstMissing(){
  for(let i=0;i<viewCount();i++)for(let t=0;t<(k==='branches'?2:1);t++)
    if(!points(row(),i)[t])return [i,t];
  return null;
}
function setPoint(i,xy,auto){
  if(k==='summary'||i>=viewCount())return;
  if(i!==a){a=i;part=points(row(),i)[0]&&k==='branches'&&!points(row(),i)[1]?1:0}
  snapshot();
  const p=xy&&xy.map(x=>Math.round(1e6*Math.min(1,Math.max(0,x)))/1e6);
  if(k==='branches')row().points[i][part]=p;
  else row().points[i]=p;
  row().decision='pending';
  if(auto){
    const next=firstMissing();
    if(next)[a,part]=next;
  }
  change();
}
function decision(v){
  if(v==='same'&&Review.problem(rows(),k,j))return;
  snapshot();row().decision=v;change();
}
function navigate(lab,kind,view=1,slot=0){
  g=lab;k=kind;s=view;j=slot;a=part=0;
  $('summary').hidden=k!=='summary';$('workspace').hidden=k==='summary';
  if(k!=='summary'){
    [a,part]=firstMissing()||[0,0];
    buildPanels();
  }
  refresh();
}
function selectStep(el,key,value){for(const btn of el.children)checked(btn,btn.dataset[key]===value)}
function pill(text,active,onclick,status){
  const b=document.createElement('button');b.textContent=text;checked(b,active);b.onclick=onclick;
  if(status)b.dataset.status=status;
  return b;
}
function header(){
  selectStep($('groups'),'g',g);selectStep($('steps'),'tab',k);
  const active=groupRows();
  $('progress').textContent=g+' 组已确认 '+active.filter(x=>x.state==='same').length+' 项　待判断 '+active.filter(x=>x.state==='draft').length+' 项';
  if(k==='summary')return;
  const text={
    branches:['在三幅图里找同一条侧支','从 P1 与 P2 之间清楚分出的侧支开始。每幅图先点分支根部，再沿侧支点方向。避开主干来向。'],
    pair:['对照同一视角下的骨性结构','左图点 XA 上的清晰骨角，中图点 CT 投影中相同的骨角。右图只做对照。先做一对，能辨认再补到 3–4 对。'],
    bone:['在三个角度找同一个固定骨点','每幅图各点一次。能确认再继续，至少 4 个、建议 6 个分散的同名点才尝试相对校正。不能确定时可以跳过。']
  };
  [$('title').textContent,$('instructions').textContent]=text[k];
  $('series').replaceChildren();
  if(k==='pair')batch().forEach((v,i)=>$('series').append(pill('S'+v.series,i===s,()=>navigate(g,k,i,0))));
  $('slots').replaceChildren();
  rows().forEach((r,i)=>$('slots').append(pill((k==='branches'?'侧支 ':'点 ')+(i+1),j===i,()=>navigate(g,k,s,i),Review.state(r,k))));
  $('legend').innerHTML=(k==='branches'?['根部','沿侧支方向']:['当前骨点']).map((t,i)=>'<span><i style="color:'+colors[i]+'"></i>'+t+'</span>').join('')+
    (k==='branches'?'<span>白圈为已确认的两处分叉</span>':'<span>绿色圈为已确认的骨点</span>');
  $('fixed').parentElement.hidden=k!=='branches';
}
function refresh(){
  header();
  $('undo').disabled=!historyRows.length;
  if(k==='summary'){summary();return}
  panels.forEach((p,i)=>{
    p.el.classList.toggle('active',a===i);
    if(i>=viewCount())return;
    p.mark.replaceChildren();
    const texts=k==='branches'?['① 根部','② 方向']:['标志点'];
    texts.forEach((t,l)=>p.mark.append(pill(t+(points(row(),i)[l]?' ✓':''),a===i&&part===l,()=>{a=i;part=l;refresh()})));
    const tag=document.createElement('span');tag.textContent=p.zoom.toFixed(1)+'×';p.mark.append(tag);
  });
  const r=row(), problem=Review.problem(rows(),k,j);
  for(const b of document.querySelectorAll('[data-d]')){
    checked(b,b.dataset.d===r.decision);
    if(b.dataset.d==='same'){b.disabled=!!problem;b.textContent=k==='branches'?'确认同一侧支':'确认同一骨点'}
  }
  $('clear').disabled=!current();
  $('next').textContent=j===rows().length-1?'继续 →':'下一项 →';
  const n=Review.flat(r,k).filter(Boolean).length,total=Review.flat(r,k).length;
  $('status').textContent=names[k]+' '+(j+1)+'　'+n+' / '+total+' 点　'+labels[r.decision];
  $('status').dataset.ok=r.decision==='same';
  const place=k==='pair'?(a===0?'XA':'CT 投影'):'S'+batch()[a].series;
  $('advice').textContent=r.decision!=='pending'?'本项判断已记录。可继续标注，也可以直接导出。修改点位后需重新确认。':
    n===total?(problem||'点位已齐。请明确选择判断，未确认的点只会作为草稿。'):
    '当前请在 '+place+' 点'+(k==='branches'?(part===0?'侧支根部。':'沿侧支方向的一点。'):'同一处骨标志。')+' 看不清可跳过，不用凑数。';
  redraw();
}
function redraw(){
  cancelAnimationFrame(painting);
  painting=requestAnimationFrame(()=>{if(k!=='summary')panels.forEach(p=>draw(p))});
}
function summary(){
  const list=Review.all(data);
  let html='<h2>复核清单</h2><p>本次共确认 '+list.filter(x=>x.state==='same').length+' 项，另有 '+draft().length+' 项草稿。只提交能看清的部分即可。点击右上角导出后，把 JSON 文件发回对话。</p>';
  html+='<div class="scroll"><table><thead><tr><th>组别</th><th>任务</th><th>已确认</th><th>不对应 / 不确定</th><th>待判断</th><th>用途</th><th></th></tr></thead><tbody>';
  const links=[];
  for(const lab of ['A','B'])for(const kind of Review.kinds)for(const view of kind==='pair'?[1,0,2]:[0]){
    const entries=list.filter(x=>x.g===lab&&x.k===kind&&x.s===view);
    const count=t=>entries.filter(x=>x.state===t).length;
    const ok=count('same'),n=count('draft');
    const msg=kind==='branches'?(ok?'方向检验':'可跳过'):kind==='pair'?(ok>=3?'可检验二维偏移':'需 3 对做检验'):(ok>=4?'可尝试相对偏移':'需 4 个同名点');
    const i=entries.find(x=>x.state==='draft')?.i??entries.find(x=>x.state==='blank')?.i??0;
    links.push([lab,kind,kind==='pair'?view:1,i]);
    html+='<tr><td>'+lab+'</td><td>'+names[kind]+(kind==='pair'?' · S'+frames[lab][view].series:'')+'</td><td>'+ok+'</td><td>'+count('skipped')+'</td><td class="'+(n?'draft':'')+'">'+n+'</td><td>'+msg+'</td><td><button>查看</button></td></tr>';
  }
  $('summary').innerHTML=html+'</tbody></table></div><p>CT 投影或 XA 中的交叉影不等于同一实体标志。标志不够时保留原机位。导出不含影像、身份、时间或自由文本。</p>';
  $('summary').querySelectorAll('button').forEach((b,i)=>b.onclick=()=>navigate(...links[i]));
}
function buildPanels(){
  panels=[];$('panels').replaceChildren();
  for(let i=0;i<3;i++){
    const v=batch()[k==='pair'?s:i],ct=k==='pair'&&i===1,combined=k==='pair'&&i===2;
    const el=document.createElement('div');el.className='panel';
    const tag=ct?(g==='A'&&v.series===2?'背景复验通过':'机位待验证'):combined?'只读 · 未做人工对齐':('第 '+v.frame+' 帧');
    el.innerHTML='<div class="bar"><b>'+(combined?'原始叠加':(ct?'CT 骨性投影':'XA')+' · S'+v.series)+'</b><span class="'+(ct&&tag==='机位待验证'?'warn':'')+'">'+tag+'</span></div><canvas width="840" height="840"></canvas><div class="marktools"></div>';
    $('panels').appendChild(el);
    const c=el.querySelector('canvas'),mark=el.querySelector('.marktools');
    const p={el,c,ctx:c.getContext('2d'),mark,v,i,ct,combined,zoom:1,pan:[0,0],hover:null};
    panels.push(p);
    if(combined){
      c.className='preview';mark.innerHTML='XA <input aria-label="叠加比例" type="range" min="0" max="100"> CT';
      const bar=mark.querySelector('input');bar.value=blend*100;bar.oninput=()=>{blend=+bar.value/100;redraw()};
    }else{
      c.tabIndex=0;c.setAttribute('aria-label',(ct?'CT':'XA')+' S'+v.series+' 标注区');installPointer(p);
    }
  }
}
const limit=(p,v)=>v.map(u=>Math.min(0,Math.max(1-p.zoom,u)));
const pos=(p,e)=>{const b=p.c.getBoundingClientRect();return [(e.clientX-b.left)/b.width,(e.clientY-b.top)/b.height]};
const world=(p,t)=>t.map((x,i)=>(x-p.pan[i])/p.zoom);
function installPointer(p){
  let grab=null;
  const c=p.c;
  c.onpointerdown=e=>{
    if(e.button!==0||!e.isPrimary)return;
    c.setPointerCapture(e.pointerId);
    grab={x:e.clientX,y:e.clientY,pan:p.pan.slice(),moved:false};
  };
  c.onpointermove=e=>{
    if(e.pointerType!=='touch')p.hover=pos(p,e);
    if(grab){
      const dx=e.clientX-grab.x,dy=e.clientY-grab.y;
      if(Math.hypot(dx,dy)>4)grab.moved=true;
      if(grab.moved){p.pan=limit(p,[grab.pan[0]+dx/c.clientWidth,grab.pan[1]+dy/c.clientHeight]);p.hover=null}
    }
    redraw()
  };
  c.onpointerleave=()=>{p.hover=null;redraw()};
  c.onpointercancel=()=>{grab=null;p.hover=null;redraw()};
  c.onpointerup=e=>{
    const loc=pos(p,e);
    if(grab&&!grab.moved&&loc.every(v=>v>=0&&v<=1))setPoint(p.i,world(p,loc),true);
    grab=null;
  };
  c.onwheel=e=>{
    e.preventDefault();
    const loc=pos(p,e),uv=world(p,loc);
    p.zoom=Math.min(6,Math.max(1,p.zoom*Math.exp(-e.deltaY*.002)));
    p.pan=limit(p,uv.map((v,i)=>loc[i]-v*p.zoom));
    p.mark.lastChild.textContent=p.zoom.toFixed(1)+'×';redraw();
  };
}
function draw(p){
  const ctx=p.ctx,N=p.c.width,unit=N/Math.max(200,p.c.clientWidth);
  const src=p.ct?p.v.ct:($('enhance').checked?p.v.enhanced:p.v.xa);
  ctx.save();ctx.setTransform(unit,0,0,unit,0,0);
  const size=N/unit, ox=size*p.pan[0],oy=size*p.pan[1],w=size*p.zoom;
  ctx.drawImage(src,ox,oy,w,w);
  if(p.combined){
    ctx.globalAlpha=blend;ctx.drawImage(p.v.ct,0,0,size,size);ctx.restore();return;
  }
  const xy=uv=>[ox+uv[0]*w,oy+uv[1]*w];
  function dot(uv,color,name,r){
    if(!uv)return;
    const [x,y]=xy(uv);ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.strokeStyle='#091721';ctx.lineWidth=4;ctx.stroke();
    ctx.strokeStyle=color;ctx.lineWidth=2;ctx.stroke();ctx.fillStyle=color;ctx.fillRect(x-1,y-1,2,2);
    ctx.font='bold 12px system-ui';ctx.strokeStyle='#102333';ctx.lineWidth=3;
    const l=x>size-32?x-24:x+9,h=y<20?y+18:y-6;
    ctx.strokeText(name,l,h);ctx.fillText(name,l,h);
  }
  if(k==='branches'&&$('fixed').checked)p.v.fixed.forEach((v,i)=>dot(v,'white','P'+(i+1),5));
  for(const [idx,r]of rows().entries())if(idx!==j&&r.decision==='same'){
    const v=points(r,p.i)[0];dot(v,'#72efbe',String(idx+1),4);
  }
  const here=points(row(),p.i);
  if(k==='branches'&&here.every(Boolean)){
    const [x,y]=xy(here[0]),[u,v]=xy(here[1]);ctx.strokeStyle=colors[1];ctx.lineWidth=1.7;
    ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.stroke();
  }
  here.forEach((v,i)=>dot(v,colors[i],k==='branches'?(i===0?'根':'向'):String(j+1),a===p.i&&part===i?7:5));
  if(p.hover&&$('lens').checked){
    const [x,y]=p.hover.map(v=>v*size),[u,v]=world(p,p.hover);
    const cx=x>size*.5?62:size-62,cy=y>size*.5?62:size-62;
    ctx.save();ctx.beginPath();ctx.arc(cx,cy,51,0,Math.PI*2);ctx.clip();
    ctx.fillStyle='#102838';ctx.fillRect(cx-52,cy-52,104,104);
    ctx.drawImage(src,cx-u*w*2.8,cy-v*w*2.8,w*2.8,w*2.8);
    ctx.strokeStyle='white';ctx.lineWidth=3;ctx.stroke();
    ctx.beginPath();ctx.moveTo(cx-14,cy);ctx.lineTo(cx+14,cy);ctx.moveTo(cx,cy-14);ctx.lineTo(cx,cy+14);
    ctx.strokeStyle='#0a2636';ctx.lineWidth=3;ctx.stroke();ctx.strokeStyle=colors[p.i===a?part:0];ctx.lineWidth=1.5;ctx.stroke();ctx.restore();
  }
  ctx.restore()
}
function download(){
  Review.validate(data,frames);
  const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  const a=document.createElement('a');a.href=url;a.download='rca_static_review.json';
  document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);
  dirty=false;$('saveState').textContent='已请求导出 · 请核对下载';
}
function setup(){
  for(const b of $('groups').children)b.onclick=()=>navigate(b.dataset.g,k,1,0);
  for(const b of $('steps').children)b.onclick=()=>navigate(g,b.dataset.tab,1,0);
  for(const b of document.querySelectorAll('[data-d]'))b.onclick=()=>decision(b.dataset.d);
  $('restore').onclick=()=>{for(const p of panels){p.zoom=1;p.pan=[0,0];p.hover=null}refresh()};
  for(const id of ['fixed','enhance','lens'])$(id).onchange=()=>redraw();
  $('undo').onclick=()=>{
    const h=historyRows.pop();if(!h)return;
    Review.items(data,h.g,h.k,h.s)[h.j]=h.r;
    if(g!==h.g||k!==h.k||s!==h.s||j!==h.j)navigate(h.g,h.k,h.s,h.j);
    a=h.a;part=h.part;change();
  };
  $('clear').onclick=()=>setPoint(a,null,false);
  $('next').onclick=()=>{
    if(j+1<rows().length)return navigate(g,k,s,j+1);
    if(k==='branches')return navigate(g,'pair',1);
    if(k==='pair'&&s!==2)return navigate(g,k,s===1?0:2);
    navigate(g,k==='pair'?'bone':'summary');
  };
  $('save').onclick=()=>{
    if(draft().length){
      $('draftText').textContent='有 '+draft().length+' 项点过坐标但没有确认。继续导出会保留这些点，求解时跳过。可在复核清单中找到它们。';
      $('exportConfirm').showModal();
    }else download();
  };
  $('back').onclick=()=>{$('exportConfirm').close();navigate(g,'summary')};
  $('partial').onclick=()=>{$('exportConfirm').close();download()};
  $('import').onclick=()=>$('file').click();
  $('file').onchange=async e=>{
    const file=e.target.files[0];if(!file)return;
    try{
      if(file.size>65536)throw new Error();
      const recovered=Review.validate(JSON.parse(await file.text()),frames);
      if(dirty&&!window.confirm('将用导入记录替换本页未导出的修改。继续吗？'))return;
      data=recovered;dirty=false;historyRows=[];$('saveState').textContent='已载入复核记录';navigate(g,'summary');
    }catch{window.alert('无法导入。请确认是本页导出的 A、B 标注文件，且帧号、点位和判断有效。')}
    finally{e.target.value=''}
  };
  window.addEventListener('keydown',e=>{
    if(k==='summary'||$('exportConfirm').open||e.target.type==='range')return;
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'){e.preventDefault();$('undo').click();return}
    const offset={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
    if(offset&&current()){e.preventDefault();setPoint(a,current().map((v,i)=>v+offset[i]/(e.shiftKey?240:960)),false)}
  });
  window.addEventListener('resize',redraw);
  window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=true}});
}
init().catch(()=>{$('fatal').hidden=false;$('fatal').textContent='复核资料未完整加载。请从本机研究目录打开，保持同级预览文件位置不变。'});
