'use strict';
const $=id=>document.getElementById(id), D=window.STUDY, R=D.summary;
const F=R.first,M=F.metrics,S=R.shadow,B=R.second;
const num=x=>x==null?'无投影':x.toFixed(2), pair=x=>x.map(num).join(' / '), pct=x=>(100*x).toFixed(1)+'%';
const check=k=>$(k).checked, time=()=>Number($('frame').value), mode=()=>$('model').value;
const mint='#36ffed', pink='#ff80c1', gold='#ffdc55', violet='#cbadff', green='#65ead9';
const grid=(id,cols,rows)=>{
 $(id).innerHTML='<table><thead><tr>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+
 rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
};
const pics=[];
function prepare(o,k){
 const img=new Image(); img.src=o[k];o[k]=img;pics.push(img.decode());
}
function canvas(id,img){
 const c=$(id).getContext('2d');c.setTransform(2,0,0,2,0,0);c.globalAlpha=1;c.drawImage(img,0,0);return c;
}
function line(c,pts,col,w=1.8,closed=false,dash=[]){
 if(!pts.length)return;
 c.save();c.beginPath();c.lineJoin='round';c.lineCap='round';c.setLineDash(dash);
 pts.forEach(([x,y],i)=>i?c.lineTo(x+.5,y+.5):c.moveTo(x+.5,y+.5));
 if(closed)c.closePath();c.strokeStyle=col;c.lineWidth=w;c.stroke();c.restore();
}
function circle(c,[x,y],r,col){
 c.beginPath();c.arc(x+.5,y+.5,r,0,Math.PI*2);c.strokeStyle=col;c.lineWidth=2.2;c.stroke();
}
function label(c,s,x,y,col){
 c.font='bold 15px Arial';c.lineWidth=3;c.strokeStyle='#10161d';c.strokeText(s,x,y);c.fillStyle=col;c.fillText(s,x,y);
}
function panel(){
 const t=time(),f=D.frames[t],variant=$('projection').value;
 $('pair').textContent='S1 '+f.pair[0]+'　/　S2 '+f.pair[1];
 const stats=mode()==='xa'?R.regular.results.trial:mode()==='contact'?R.free.results.trial:F.mesh[mode()];
 $('ratio').textContent='网格内长度 '+pct(stats.per_frame_inside_length_fraction[t]);
 for(const [a,o] of f.views.entries()){
  const c=canvas('c'+(a+1),o.image);
  $('s'+(a+1)).textContent='均值 '+num(o[variant==='fit'?'mean':variant+'Mean'])+' px';
  if(check('obs'))line(c,o.trace,gold,3.7);
  if(check('edge'))line(c,o.contours[mode()],violet,2,true,[5,4]);
  if(check('compare')&&variant!=='legacy')line(c,o.legacy,'#fff',1.4,false,[6,4]);
  line(c,o[variant],mint,1.8);
  if(check('side')&&variant==='fit')for(const b of Object.values(f.side))line(c,b.projection[a],'#f7efcd',1.9);
  if(check('mark'))for(const b of f.marks){
   const point=b.xy[a];
   circle(c,point,8,pink);
   if(variant==='fit'){circle(c,b.pred[a],2,mint);line(c,[point,b.pred[a]],pink,1.4)}
   label(c,b.branch+(variant==='fit'?' '+num(b.drift[a]):''),point[0]+11,point[1]-6,pink);
  }
 }
 $('status').textContent='本帧估计曝光间相对位移 '+num(M.drift_mm[t])+' 模型 mm　·　'+
   (f.marks.length?f.marks.map(b=>b.branch+' 根部　上轮 '+pair(b.baseline)+' → 补偿 '+pair(b.drift)+' px').join('　　 '):'没有已确认的根部坐标')+
   (mode()==='contact'?'　·　弱先验试验触及旋转上限':'');
}
function edges(){
 const t=+$('s7').value,f=D.s7[t],kind=$('which').value;
 const radial=rad=>rad.map((r,i)=>[S.center[0]+r*Math.cos(i*Math.PI/24),S.center[1]+r*Math.sin(i*Math.PI/24)]);
 $('drno').textContent=t;$('oldError').textContent='全帧均值 '+num(S.shadow.legacy.absolute_px)+' px';
 const q=kind==='dynamic'?S.dynamic:S.shadow[kind];
 $('newError').textContent='全帧均值 '+num(q.absolute_px)+' px';
 const a=canvas('dr0',f.image),b=canvas('dr1',f.image),c=canvas('dr2',f.image);
 if(check('outer')){
  line(a,radial(S.shadow.legacy.radii),mint,2.3,true);
  line(b,radial(kind==='dynamic'?q.radii[t]:q.radii),mint,2.3,true);
 }
 if(check('hand'))for(const ctx of [a,b])line(ctx,f.arc,gold,2.2);
 line(c,S.contours.heart,violet,2,true);line(c,S.contours.aorta,'#ff8c67',2,true);line(c,S.contours.pulmonary,mint,1.7,true);
}
function bones(){
 for(const n of [1,2,7]){
  const c=canvas('bone'+n,D.bones[n]);
  for(const [key,col] of [[9,mint],[10,gold]]){
   if(!check('t'+key))continue;
   const pts=S.bone[n][key].contour;
   line(c,pts,col,2,true);const p=pts.reduce((a,b)=>a[0]<b[0]?a:b);
   label(c,'T'+key,p[0]-34,p[1],col);
  }
  if(check('arcs')&&n!==1)for(const group of D.arcs[n])for(const pts of group)line(c,pts,pink,2);
 }
}
function secondary(){
 const t=+$('bframe').value,k=$('lag').value,row=B.phase_windows[k],names=row.pairs[t];
 $('secondPair').textContent=names.join(' / ');
 for(let a=0;a<2;a++){
  const suffix=(a+2)+'_'+names[a],sec=D.secondary,c=canvas('b'+(a+2),sec['image'+suffix]);
  line(c,sec['trace'+suffix],gold,3.7);
  if(check('before'))line(c,sec['projection_'+k+'_zero'][t][a],'white',1.4,false,[6,4]);
  line(c,sec['projection_'+k+'_drift'][t][a],mint,1.8);
  $('bn'+(a+2)).textContent='本帧 '+num(row.drift.per_frame_mean_px[t][a])+' px';
 }
 $('bscore').innerHTML='无补偿　'+pair(row.zero.mean_px)+' px<br><b>补偿后　'+pair(row.drift.mean_px)+' px</b><br><span>邻帧预测　'+pair(row.hold.means.drift_prediction)+' px</span>';
}
function tables(){
 const held=M.hold.means;
 $('summary').innerHTML=[['补偿回投 · S1 / S2',pair(M.drift.mean_px)+' px'],['分叉根部 · 6 次观测',num(F.mean_mark_px.drift)+' px'],['S7 组合外缘 · 静态',num(S.shadow.superior.absolute_px)+' px'],['原联合网格内主干长度',pct(F.mesh.joint.fraction_by_length)]].map(([k,x])=>'<div>'+k+'<b>'+x+'</b></div>').join('');
 const pick=(j,str)=>'<button data-t="'+j+'">'+str+'</button>';
 grid('rootTable',['分叉','定位帧对','上轮偏差 px','无补偿对照 px','中点回投 px','补偿后偏差 px'],F.marks.map(x=>[x.branch,pick(x.s1-18,x.s1+' / '+x.s2),pair(x.baseline),pair(x.zero),pair(x.reference),pair(x.drift)]));
 grid('poses',['主病例模型','网格内长度','全路径间距偏差 mm','分段留出偏差 mm','S1 边缘 px','额外旋转'],[
 ['原动态网格',pct(F.mesh.joint.fraction_by_length),num(R.free.results.base.mae_mm),'—',num(R.free.results.base.absolute_s1_edge_px),'—'],
 ...[[R.regular,'强先验'],[R.free,'弱先验']].map(([p,label])=>[label,pct(p.results.trial.fraction_by_length),num(p.results.trial.mae_mm),num(p.held_mae_mm),num(p.results.trial.absolute_s1_edge_px),num(p.trial.rotation_deg)+'°'+(p.trial.bound_hit?' · 触界':'')])]);
 $('poseNote').textContent='间距偏差相对假设的 +1.5 mm 间距计算。每次留出一个连续主干区段及缓冲区，五折共享原运动和三维路径。两种试验的远端误差均增大，默认保留原网格。';
 $('bones').innerHTML=[1,2,7].map(n=>'<article><h3>主病例　S'+n+'<span>稳像背景</span></h3><canvas id="bone'+n+'" width="1024" height="1024"></canvas></article>').join('');
 grid('boneTable',['视角','CT 区域','局部 NCC','上移对照 · 同位 / 错层','下移对照 · 同位 / 错层','训练外 NCC'],[1,2,7].flatMap(n=>[9,10].map(k=>{
  const v=S.bone[n][k];return ['S'+n,'T'+k,num(v.ncc),...v.shift_controls.map(c=>pair([c.aligned,c.other])),num(v.outside_training_ncc)];
 })));
 grid('btable',['S3 − S2','无补偿回投','补偿后回投','排除此帧估计位移','整对帧缺失预测'],[-2,-1,0].map(l=>{
   const r=B.phase_windows[l];return [l,pair(r.zero.mean_px),pair(r.drift.mean_px),pair(r.hold.means.drift_refit),pair(r.hold.means.drift_prediction)];
 }));
 grid('scores',['实验','主干平均偏差','主干 P95','反向均值','人工根部均值'],[['上轮联合','baseline',R.baseline],['本轮无补偿','zero',M.zero],['本轮中点直接回投','reference',M.reference],['本轮补偿','drift',M.drift]].map(([label,k,x])=>[label,pair(x.mean_px),pair(x.p95_px),pair(x.reverse_px),num(F.mean_mark_px[k])]));
 $('limit').textContent='逐对排除后估计位移，再读取该对中心线做重建，误差为 '+pair(held.drift_refit)+' px。整对帧均缺失时，只靠前后帧预测为 '+pair(held.drift_prediction)+' px。曝光间位移也可能包含相位和标定误差。';
 grid('folds',['帧对','补偿回投','排除此帧估计位移','整对缺失 · 无补偿','整对缺失 · 补偿'],M.hold.rows.map((x,i)=>[pick(i,D.frames[i].pair.join(' / ')),pair(M.drift.per_frame_mean_px[i]),pair(x.drift_refit),x.zero_prediction?pair(x.zero_prediction):'—',x.drift_prediction?pair(x.drift_prediction):'—']));
}
const bytes=s=>{
 const raw=atob(s),result=new Uint8Array(raw.length);
 for(let i=0;i<raw.length;i++)result[i]=raw.charCodeAt(i);
 return result;
};
async function libraries(){
 const code=k=>new TextDecoder().decode(bytes(window.LOCAL_3D[k]));
 const url=s=>URL.createObjectURL(new Blob([s],{type:'text/javascript'}));
 const core=url(code('core')),three=url(code('three').replaceAll('./three.core.min.js',core));
 const control=url(code('controls').replace("from 'three';","from '"+three+"';"));
 try{return [await import(three),(await import(control)).OrbitControls]}
 finally{[core,three,control].forEach(u=>URL.revokeObjectURL(u))}
}
const floats=s=>new Float32Array(bytes(s).buffer);
function hermite(pos,vel,stride,t,target){
 const k=Math.min(5,Math.floor(t)),r=t-k,x=1-r,a=x*x*(1+2*r),b=x*x*r,c=1-a,d=-x*r*r;
 for(let i=0,p=k*stride;i<stride;i++,p++){
  target[i]=a*pos[p]+b*vel[p]+c*pos[p+stride]+d*vel[p+stride];
 }
}
let update3D=()=>{},playing=false,cursor=4,dir=1,then=0;
function show(t){
 const j=Math.max(0,Math.min(6,Math.round(t)));
 $('frame').value=j;panel();
}
function step(t){
 if(!playing)return;
 cursor+=dir*Math.min(75,t-then)/490;
 if(cursor>=6||cursor<=0){cursor=Math.max(0,Math.min(6,cursor));dir*=-1}
 then=t;if(time()!==Math.round(cursor))show(cursor);
 update3D(cursor);requestAnimationFrame(step);
}
function pause(){playing=false;$('play').textContent='▶　播放'}
function select(t){pause();show(t);cursor=time();update3D(cursor)}
async function scene(){
 const [T,Orbit]=await libraries(),host=$('scene');
 const view=new T.Scene(),cam=new T.PerspectiveCamera(36,1,1,1600);
 const draw=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true});
 draw.setPixelRatio(Math.min(window.devicePixelRatio,2));host.appendChild(draw.domElement);
 const center=new T.Vector3(...D.center);
 cam.up.set(0,0,1);cam.position.copy(center).add(new T.Vector3(-105,-267,64));
 const ctl=new Orbit(cam,draw.domElement);ctl.target.copy(center);ctl.minDistance=65;ctl.maxDistance=720;ctl.update();ctl.saveState();
 const render=()=>draw.render(view,cam);
 ctl.addEventListener('change',render);
 $('home').onclick=()=>{ctl.reset();render()};
 new ResizeObserver(()=>{draw.setSize(host.clientWidth,host.clientWidth,false);render()}).observe(host);
 view.add(new T.HemisphereLight(0xe2f5ff,0x46506a,1.6));
 const key=new T.DirectionalLight(0xffffff,2.1);key.position.set(-.6,-.7,1);view.add(key);
 const geo=new T.BufferGeometry(),pos=new Float32Array(D.vertices*3);
 geo.setIndex(new T.BufferAttribute(new Uint32Array(bytes(D.faces).buffer),1));geo.setAttribute('position',new T.BufferAttribute(pos,3));
 const mat=new T.MeshPhongMaterial({color:0x88accd,side:T.DoubleSide,shininess:18,transparent:true,depthWrite:false,flatShading:false});
 const surface=new T.Mesh(geo,mat);surface.frustumCulled=false;view.add(surface);
 const data=floats(D.paths),velocity=floats(D.velocity),path=new Float32Array(3*D.samples);
 for(const o of Object.values(D.heart))for(const k in o)o[k]=floats(o[k]);
 const red=new T.Color('#ff7955'),blue=new T.Color('#49f8e6');
 const lineMat=new T.MeshBasicMaterial({vertexColors:true,transparent:true,depthWrite:false});
 const white=new T.MeshBasicMaterial({color:0xffecbd,transparent:true});
 const branches=new T.Group();view.add(branches);
 let trunk=null,last='',lastT=-1;
 function tube(points,r,count,material){
   const g=new T.TubeGeometry(new T.CatmullRomCurve3(points),count,r,7,false);
   const object=new T.Mesh(g,material);object.renderOrder=2;return object;
 }
 update3D=t=>{
  const m=mode(),h=D.heart[m],j=Math.round(t);
  mat.opacity=1-Number($('opacity').value)/100;
  if(lastT===t&&last===m+check('side')){render();return}
  lastT=t;last=m+check('side');
  hermite(h.vertices,h.velocity,pos.length,t,pos);geo.attributes.position.needsUpdate=true;geo.computeVertexNormals();
  hermite(data,velocity,path.length,t,path);
  if(trunk){view.remove(trunk);trunk.geometry.dispose()}
  const pts=[];for(let i=0;i<D.samples;i+=5)pts.push(new T.Vector3().fromArray(path,3*i));
  trunk=tube(pts,1.35,200,lineMat);
  const count=trunk.geometry.attributes.position.count,tint=new Float32Array(3*count);
  for(let i=0;i<count;i++){
    const station=Math.round(Math.floor(i/8)*(D.samples-1)/200);
    (h.distance[j*D.samples+station]<0?red:blue).toArray(tint,3*i);
  }
  trunk.geometry.setAttribute('color',new T.BufferAttribute(tint,3));view.add(trunk);
  for(const b of branches.children)b.geometry.dispose();branches.clear();
  if(check('side'))for(const b of Object.values(D.frames[j].side)){
   const shift=new T.Vector3().fromArray(path,3*b.root).sub(new T.Vector3(...b.curve[0]));
   branches.add(tube(b.curve.map(p=>new T.Vector3(...p).add(shift)),.72,60,white));
  }
  render();
 };
 update3D(cursor);host.dataset.ready='true';
}
async function start(){
 for(const f of D.frames)for(const v of f.views)prepare(v,'image');
 for(const f of D.s7)prepare(f,'image');
 for(const k of Object.keys(D.bones))prepare(D.bones,k);
 for(const k of Object.keys(D.secondary))if(k.startsWith('image'))prepare(D.secondary,k);
 tables();await Promise.all(pics);show(5);cursor=5;edges();secondary();bones();
 $('frame').oninput=()=>select(time());
 $('prev').onclick=()=>select(time()-1);$('next').onclick=()=>select(time()+1);
 $('play').onclick=()=>{if(playing){pause();select(time());return}then=performance.now();playing=true;$('play').textContent='Ⅱ　暂停';requestAnimationFrame(step)};
 for(const k of ['obs','edge','mark','side','model','opacity','projection','compare'])$(k).oninput=()=>{panel();update3D(cursor)};
 for(const k of ['s7','hand','outer','which'])$(k).oninput=edges;
 for(const k of ['arcs','t9','t10'])$(k).oninput=bones;
 for(const k of ['bframe','lag','before'])$(k).oninput=secondary;
 for(const b of document.querySelectorAll('button[data-t]'))b.onclick=()=>{select(+b.dataset.t);$('primary').scrollIntoView()};
 document.body.dataset.ready='true';
 try{await scene()}catch(e){$('scene').textContent='请使用支持 WebGL 2 的本机浏览器。';console.error(e)}
}
start().catch(e=>{console.error(e);$('status').textContent='读取本机数据失败，请检查文件完整性。'});
