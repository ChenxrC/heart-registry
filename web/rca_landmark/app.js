'use strict';
const $=id=>document.getElementById(id), groups=window.AUDIT.result.groups,decoded={};
const fmt=n=>n.toFixed(2);
function el(p,t,text){const a=document.createElement(t);if(text)a.textContent=text;p.appendChild(a);return a}
let index=0,yaw=0,pitch=0,grip=null;
const canvas=$('scene');
function line(c,a,b,color,w){
 c.beginPath();c.moveTo(...a);c.lineTo(...b);c.strokeStyle=color;c.lineWidth=w;c.stroke();
}
function disk(c,q,r,color){
 c.beginPath();c.arc(...q,r,0,2*Math.PI);c.fillStyle=color;c.fill();
}
function reset(){
 const [a,b]=groups[index].fit.directions;
 const axis=a.map((v,j)=>a[(j+1)%3]*b[(j+2)%3]-a[(j+2)%3]*b[(j+1)%3]);
 // Look obliquely across the common perpendicular and the ray pair.
 const n=axis.map((v,i)=>v*.7+(a[i]+b[i])*.52);
 yaw=Math.atan2(n[0],n[1]);pitch=Math.atan2(n[2],Math.hypot(n[0],n[1]));scene();
}
function scene(){
 const c=canvas.getContext('2d'),g=groups[index],a=g.fit;
 c.fillStyle='#0b1620';c.fillRect(0,0,820,390);
 const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
 function screen(point){
  const [x,y,z]=point.map((v,j)=>v-a.xyz_model_mm[j]);
  return [410+5.2*(x*cy-y*sy),195+5.2*((x*sy+y*cy)*sp-z*cp)];
 }
 const ends=a.endpoints_model_mm.map(screen);
 const colors=['#75b7ff','#62e5bd'];
 a.endpoints_model_mm.forEach((pt,j)=>{
   const u=a.directions[j],shift=d=>screen(pt.map((v,k)=>v+d*u[k]));
   line(c,shift(-33),shift(33),colors[j],4);
   c.font='23px Segoe UI';c.fillStyle=colors[j];c.fillText('S'+g.clicks[g.pair[j]].series,24,36+35*j);
 });
 line(c,...ends,'#f4f6fa',4);
 ends.forEach((pt,j)=>disk(c,pt,6,colors[j]));disk(c,[410,195],7,'#ffc472');
 line(c,[25,352],[77,352],'#bed1de',3);c.font='19px Segoe UI';c.fillStyle='#bed1de';c.fillText('10 mm',87,359);
 c.font='22px Segoe UI';c.fillText(fmt(a.gap_model_mm)+' mm',665,359);
}
function image(fig,g,k){
 const q=g.views[k],m=g.clicks[k],held=k===g.held;
 fig.className=held?'held':'input';
 const header=el(fig,'figcaption','S'+m.series+'　·　第 '+(m.index+1)+' 帧');
 el(header,'span',held?'留出检验':'重建输入');
 const a=el(fig,'canvas');a.width=a.height=560;const c=a.getContext('2d');
 const pix=p=>p.map(x=>(x-61.5)*240/388);
 const raw=pix(q.observed_xy),pred=pix(q.predicted_xy);
 const d=$('zoom').checked?116:240;
 const origin=raw.map((x,j)=>Math.min(240-d,Math.max(0,(x+pred[j]-d)/2)));
 c.drawImage(decoded[k],...origin,d,d,0,0,560,560);
 const point=p=>p.map((x,i)=>(x-origin[i])*560/d);
 const pos=point(raw),to=point(pred);
 if($('obs').checked&&$('pred').checked){
   line(c,pos,to,'#112630',5);line(c,pos,to,'#f3f8ff',2.3);
 }
 if($('obs').checked){
   c.beginPath();c.arc(...pos,11,0,Math.PI*2);c.lineWidth=7;c.strokeStyle='#102128';c.stroke();
   c.lineWidth=3.5;c.strokeStyle='#69ffdb';c.stroke();
 }
 if($('pred').checked){
   const [x,y]=to;
   for(const [color,w] of [['#271e18',7],['#ffbd51',3.8]]){
    line(c,[x-12,y],[x+12,y],color,w);line(c,[x,y-12],[x,y+12],color,w);
   }
 }
 const read=el(fig,'div');read.className='reading';
 const dist=el(read,'strong',(held?'留出偏差 ':'输入残差 ')+fmt(q.error_px)+' px');if(held)dist.className='gold';
 el(read,'div','回投减人工　Δx '+fmt(q.delta_xy[0])+'　 Δy '+fmt(q.delta_xy[1]));
}
function show(n){
 index=n;const g=groups[index];$('images').replaceChildren();
 document.querySelectorAll('nav button').forEach((b,j)=>b.setAttribute('aria-pressed',String(j===index)));
 document.querySelectorAll('tbody tr').forEach((r,j)=>r.classList.toggle('selected',j===index));
 const s=k=>'S'+g.clicks[k].series;
 $('note').textContent=g.pair.map(s).join(' + ')+' 重建分叉点，回投到未参与计算的 '+s(g.held)+'。白线连接两点，误差按原始图像像素计算。';
 for(const k of [...g.pair,g.held])image(el($('images'),'figure'),g,k);
 $('sensitivity').textContent='每个坐标分别扰动 ±2 个预览像素或保持不变。729 种组合的留出偏差为 '+g.perturbation.range_px.map(fmt).join('–')+' px。';
 $('floor').textContent='固定相机，要用一个静止空间点解释这三张图，至少有一个坐标需偏移约 '+fmt(g.all_component_floor_px[1])+' 个原图像素。这个检验不改变上面的预测。';
 $('source').textContent='同一分叉已由用户确认，依据为'+(g.confirmation.source==='export'?'原始导出。':'补充回复。')+' 三个时刻的对应关系尚未核实。';
 reset();
}
async function start(){
 await Promise.all(Object.entries(window.AUDIT.images).map(async([k,src])=>{
   const a=new Image();a.src='data:image/png;base64,'+src;await a.decode();
   if(a.width!==240||a.height!==240)throw Error('Preview size');decoded[k]=a;
 }));
 groups.forEach((g,i)=>{
   const s=k=>'S'+g.clicks[k].series;
   const button=el($('tabs'),'button',g.label+' 组　'+fmt(g.held_error_px)+' px');
   const row=$('rows').insertRow();
   for(const text of [g.label,g.pair.map(s).join(' + '),fmt(g.fit.gap_model_mm)+' mm',s(g.held),fmt(g.held_error_px)+' px'])row.insertCell().textContent=text;
   row.onclick=button.onclick=()=>show(i);
 });
 for(const id of ['obs','pred','zoom'])$(id).onchange=()=>show(index);
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);grip=[e.clientX,e.clientY,yaw,pitch]};
 canvas.onlostpointercapture=()=>grip=null;
 canvas.onpointermove=e=>{if(!grip)return;yaw=grip[2]+(e.clientX-grip[0])*.012;pitch=grip[3]+(e.clientY-grip[1])*.012;scene()};
 $('reset').onclick=reset;show(0);document.body.dataset.ready='true';
}
start().catch(e=>{$('note').textContent='读取本机预览失败。';throw e});
