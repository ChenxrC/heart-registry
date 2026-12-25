'use strict';
const $=id=>document.getElementById(id);
const {summary,pixels}=window.REVIEW;
const {groups,counts}=summary;
const imgs={},points={},votes={};
const angle=n=>n.toFixed(2)+'°';
let which=0;
const picks=groups.map(g=>g.initial.slice());
const title=i=>'ABC'[i]+' 组'+[' · 首选',' · 备选',' · 备选'][i];
function make(parent,tag,text,cls){
  const el=document.createElement(tag);el.textContent=text||'';if(cls)el.className=cls;
  parent.appendChild(el);return el;
}
function keyAt(i,j){return groups[which].views[i].run_key+'_'+j}
function current(){return groups[which].views.map((v,i)=>keyAt(i,picks[which][i]))}
function update(){
  const ids=current(),count=ids.filter(id=>points[id]).length;
  $('counter').textContent='已点 '+count+' / 3';
  $('decision').value=votes[ids.join('|')]||'pending';
  $('msg').textContent= count===3?'已点满三幅，请单独选择判断。修改点位会清除该点相关的判断。':'三图无法共同辨认时，可选择“看不清或疑似重叠”。';
}
function change(id,xy){
  if(xy)points[id]=xy;else delete points[id];
  Object.keys(votes).filter(k=>k.split('|').includes(id)).forEach(k=>delete votes[k]);
}
function display(){
  const g=groups[which],best=g.geometry.best;
  document.querySelectorAll('#cases button').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===which)));
  $('label').textContent=g.case_key.slice(0,8).toUpperCase();$('note').textContent=g.note;
  $('gallery').replaceChildren();$('angles').replaceChildren();
  g.views.forEach((v,i)=>{
    const hold=v.run_key===best.holdout_run_key;
    const fig=make($('gallery'),'figure','',hold?'hold':'fit');
    const cap=make(fig,'div','S'+v.series+'　'+v.angles.map(angle).join(' / '),'cap');
    make(cap,'span',hold?'拟留出验证':'拟用于重建');
    const canvas=make(fig,'canvas');canvas.width=canvas.height=480;
    canvas.setAttribute('aria-label','S'+v.series+' 裁边预览');
    const idx=picks[which][i], id=keyAt(i,idx);
    const ctx=canvas.getContext('2d');
    ctx.drawImage(imgs[id],0,0,480,480);
    if(points[id]){
      const [x,y]=points[id].map(n=>n*480);
      ctx.beginPath();ctx.arc(x,y,10,0,Math.PI*2);
      ctx.lineWidth=5;ctx.strokeStyle='#001013';ctx.stroke();
      ctx.lineWidth=2.7;ctx.strokeStyle='#73ffdf';ctx.stroke();
    }
    canvas.onclick=e=>{
      const b=canvas.getBoundingClientRect();
      change(id,[(e.clientX-b.left)/b.width,(e.clientY-b.top)/b.height]);display();
    };
    const controls=make(fig,'div','','switch');
    v.view_frames.forEach(n=>{
      const btn=make(controls,'button','第 '+(n+1)+' 帧');
      btn.setAttribute('aria-pressed',String(n===idx));
      btn.onclick=()=>{picks[which][i]=n;display()};
    });
    const sub=make(fig,'div','','sub');
    make(sub,'span',v.n+' 帧　·　段内 '+(idx*v.timing.frame_time_ms/1000).toFixed(3)+' s');
    make(sub,'span','起拍 +'+v.timing.offset_s.toFixed(3)+' s');
  });
  g.geometry.pairs.forEach(pair=>{
    const fit=pair.run_keys.every(k=>best.baseline.run_keys.includes(k));
    const row=$('angles').insertRow();if(fit)row.className='baseline';
    for(const text of [pair.series.map(s=>'S'+s).join(' / '),angle(pair.patient_x_deg),angle(pair.rotated_u_deg),fit?'双视角重建':'跨视角检验'])row.insertCell().textContent=text;
  });
  $('detail').textContent='两种角度约定下，最小夹角为 '+angle(best.min_angle_deg)+'。帧间隔 '+g.views[0].timing.frame_time_ms+' ms。心电同步情况需独立核实。';
  update();
}
function choose(mode){
  const g=groups[which];picks[which]=mode===-1?g.initial.slice():g.views.map(v=>v.view_frames[mode]);display();
}
$('decision').onchange=()=>{
  const ids=current();
  if($('decision').value==='same'&&!ids.every(k=>points[k])){
    $('decision').value=votes[ids.join('|')]||'pending';$('msg').textContent='确认共同分叉前请先在三幅图上分别点出位置。';return;
  }
  votes[ids.join('|')]=$('decision').value;
  $('msg').textContent='判断已保存在本页内存中，请导出后再关闭。';
};
$('first').onclick=()=>choose(0);$('later').onclick=()=>choose(1);$('reset').onclick=()=>choose(-1);
$('clear').onclick=()=>{current().forEach(id=>change(id,null));display()};
$('save').onclick=()=>{
  const records=groups.map((g,n)=>({case_key:g.case_key,study_key:g.study_key,views:g.views.map((v,i)=>({
    run_key:v.run_key,series:v.series,crop_xyxy:v.crop,active_index:picks[n][i],
    frames:v.view_frames.map(frame=>({index_zero_based:frame,normalized_xy:points[v.run_key+'_'+frame]||null}))
  }))}));
  const obj={schema:'xa-preview-v1',usage:'Cropped preview hints only. Not calibrated landmarks or phase matches.',records,votes};
  const a=document.createElement('a');
  const url=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}));
  a.href=url;a.download='rca_three_view_review.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
async function start(){
  $('stats').textContent=counts.cases+' 个训练目录　/　'+counts.studies+' 次检查　/　3 组预览';
  const loads=[];
  groups.forEach((g,n)=>{
    const b=make($('cases'),'button',title(n));b.onclick=()=>{which=n;display()};
    g.views.forEach(v=>v.view_frames.forEach((idx,k)=>{
      const image=new Image();image.src='data:image/png;base64,'+pixels[v.run_key][k];
      imgs[v.run_key+'_'+idx]=image;loads.push(image.decode());
    }));
  });
  await Promise.all(loads);display();document.body.dataset.ready='true';
}
start().catch(e=>{$('note').textContent='无法载入本地预览，请检查文件。';throw e});
