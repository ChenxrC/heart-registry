'use strict';
const $=id=>document.getElementById(id), D=window.STUDY, R=D.summary;
const audit=R.audit, motion=R.motion, ca=R.joint, v=R.rca, best=v.phase_windows.best;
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
 const t=time(), f=D.frames[t], k=mode();
 $('pair').textContent='S1 '+f.pair[0]+'　/　S2 '+f.pair[1];
 $('ratio').textContent='网格内长度 '+pct(motion.comparisons[k].per_frame_inside_length_fraction[t]);
 for(let a=0;a<2;a++){
  const o=f.views[a],c=canvas('c'+(a+1),o.image);
  $('s'+(a+1)).textContent='均值 '+num(o.mean)+' · P95 '+num(o.p95)+' px';
  if(check('edge'))line(c,o.contours[k],violet,2,true,[7,4]);
  if(check('obs'))line(c,o.trace,gold,3.6);
  if(check('fit'))line(c,o.fit,mint,1.65);
  if(check('side'))for(const branch of Object.values(f.side))line(c,branch.projection[a],'#fff',2);
  if(check('mark'))for(const b of f.marks){
    const xy=b.xy[a];circle(c,xy,8,pink);circle(c,b.pred[a],2.4,mint);
    line(c,[xy,b.pred[a]],pink,1.4);
    label(c,b.branch+' '+num(b.error_px[a]),xy[0]+10,xy[1]-6,pink);
  }
 }
 $('findings').textContent=(k==='contact'?'平移达到搜索边界，只作对照。':'')+
 (f.marks.length?'人工分叉根部误差　'+f.marks.map(x=>x.branch+'　'+pair(x.error_px)+' px').join('　　 '):'本帧对没有人工确认的根部坐标。')+
 '　　切换网格时相机和右冠保持不变。';
}
function bones(){
 const kind=$('cal').value;
 for(const key of ['orig','alt'])$(key).disabled=kind!=='joint';
 for(const n of [1,2,7]){
  const o=D.views[n],c=canvas('b'+n,o.background), row=ca.views[n];
  const score=kind==='joint'?row:row[kind];
  $('ncc'+n).textContent='留出 NCC　'+score.held.toFixed(3);
  c.globalAlpha=+$('mix').value/100;c.drawImage(o[kind],0,0);c.globalAlpha=1;
  if(check('holds')){c.globalCompositeOperation='screen';c.globalAlpha=.38;c.drawImage(o.held,0,0);c.globalCompositeOperation='source-over';c.globalAlpha=1}
  if(n===1)continue;
  if(kind==='joint')for(const [input,key,col] of [['orig','original',pink],['alt','candidate',mint]]){
   if(!check(input))continue;
   for(const entry of o[key]){
    line(c,entry.uv,col,n===2?2:1.7,true);
    const xs=entry.uv.map(p=>p[0]),ys=entry.uv.map(p=>p[1]);
    const mid=(Math.min(...ys)+Math.max(...ys))/2;
    if(mid>=0&&mid<=511)label(c,entry.level,Math.max(5,Math.min(476,Math.min(...xs)-30)),Math.max(17,mid),col);
   }
  }
  if(check('arcs'))o.arcs.forEach((group,i)=>group.forEach(a=>{
    line(c,a,gold,2.3);const far=a.reduce((p,q)=>p[0]>q[0]?p:q);label(c,'R'+(i+1),Math.min(482,far[0]+4),far[1],gold);
  }));
 }
}
function edges(){
 const t=+$('s7').value,j=+$('xa').value,o=D.s7[t],f=D.frames[j].views[0];
 $('clock').textContent='帧 '+t;$('s1b').textContent='帧 '+D.frames[j].pair[0];
 const c=canvas('dr',o.image);line(c,o.base,violet,2.4,true,[7,5]);line(c,o.moved,mint,1.6,true);line(c,o.arc,gold,1.8);
 const b=canvas('edgeview',f.image);line(b,f.contours.static,violet,2.4,true,[7,5]);line(b,f.contours.joint,mint,1.7,true);
 for(const p of f.edge)circle(b,p,2.3,gold);
}
function tables(){
 const L=audit.level_sensitivity, M=motion.motion.internal_frame_means, H=audit.camera_sensitivity.joint.held_means;
 const level=i=>'T'+(8+i)+'–T'+(10+i);
 $('summary').innerHTML=[['主干回投均值 · S1 / S2',pair(best.mean_px)+' px'],['人工分叉 · 3 对坐标',num(v.mark_mean_px)+' px'],['邻帧预测 · S1 / S2',pair(H.interpolated)+' px'],['联合形变 · 网格内主干长度',pct(motion.comparisons.joint.fraction_by_length)]].map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('');
 grid('rootTable',['分叉','定位帧对','S1 / S2 根部误差 px','自由三角化回投 px','射线间距 · 模型 mm'],v.marks.map(x=>[x.branch,'<button data-t="'+(x.s1-18)+'">'+x.s1+' / '+x.s2+'</button>',pair(x.error_px),pair(x.midpoint_px),num(x.ray_gap_mm)]));
 $('bones').innerHTML=[1,2,7].map(n=>'<article><h3>S'+n+'<span id="ncc'+n+'"></span></h3><canvas width="1024" height="1024" id="b'+n+'"></canvas></article>').join('');
 $('conflict').textContent='骨性编号仍有冲突。只用中段 R2 选编号时，S2 倾向 '+level(L.s2)+'，S7 倾向 '+level(L.s7)+'。请对照旧编号和人工弧线，不能把两组同名区域直接当成同一块椎体。';
 grid('levels',['编号假设','S2 选择段 R2','S2 保留两段均值','S7 选择段 R2','S7 保留两段均值'],[-3,-2,-1,0,1,2].map(i=>{
  const x=L.hypotheses[i];
  return [level(i)+(i===0?' · 原编号':''),...[2,7].flatMap(k=>[num(x[k].r2),num(x[k].outer_mean)])];
 }));
 grid('motionTable',['网格','S1 边缘 px','近血管 S1 / S2 px'],Object.entries({static:'静态',xa:'仅 XA',joint:'XA + S7'}).map(([k,name])=>[name,num(M[k].edge_sample_x_px),pair(M[k].near_rca_px)]));
 const s=motion.s7;
 $('dynamic').textContent='S7 径向运动拟合从 '+num(s.static_motion_px)+' 降至 '+num(s.fit_motion_px)+' px。绝对轮廓仍偏离 '+num(s.fit_absolute_px)+' px。对 XA 留出帧的改善很小。';
 const names={raw:'旧原始',rigid:'旧整体刚移',previous:'旧贴附',reviewed:'旧人工约束 · 分叉参与拟合'};
 grid('compare',['模型','主干均值','主干 P95','人工分叉均值','网格内长度'],[
 ...R.legacy.map(x=>[names[x.version],pair(x.trunk_px.map(z=>z.mean)),pair(x.trunk_px.map(z=>z.p95)),num(x.mark_mean_px),num(x.inside_length_pct)+'%']),
 ...Object.entries({static:'固定相机 · 静态 CT',xa:'固定相机 · 仅 XA',joint:'固定相机 · XA + S7',contact:'固定相机 · 平移试验'}).map(([k,name])=>[name,pair(best.mean_px),pair(best.p95_px),num(v.mark_mean_px),pct(motion.comparisons[k].fraction_by_length)])]);
 grid('folds',['定位帧对','主干均值','留出预测','沿用前帧','联合网格内长度'],D.frames.map((f,t)=>{
  const row=audit.camera_sensitivity.joint.folds.find(x=>x.s1===f.pair[0]);
  return ['<button data-t="'+t+'">'+f.pair.join(' / ')+'</button>',pair(f.views.map(x=>x.mean)),row?pair(row.interpolated.mean_px):'—',row?pair(row.previous.mean_px):'—',pct(motion.comparisons.joint.per_frame_inside_length_fraction[t])];
 }));
 if(s.by_direction)$('dynamic').textContent+=' 上 / 下 / 左 / 右四区偏差依次为 '+pair(['upper','lower','left','right'].map(k=>s.by_direction[k].fit_absolute_px))+' px。';
 $('conclusion').textContent='主干回投更好，人工分叉偏差却增大。旧版贴附后的零穿入由约束产生。现有证据无法判定哪版更接近真实三维位置。';
 $('grades').innerHTML=[
 ['拟合内 · 七对造影','按分叉间距相关选择 −4 帧，相关系数 '+R.phase.best.r.toFixed(3)+'。另有 +3 帧候选，共六对，无法仅用回投误差证明同相。'],
 ['条件复核 · 五对留出','只用相邻帧预测为 '+pair(H.interpolated)+' px，沿用前帧为 '+pair(H.previous)+' px。相机、全局时差及分割流程共享。人工根部未参与本轮优化。'],
 ['已知真值 · 仿真','固定相机及正确点对应，模拟每个坐标 1 px 标准差噪声，三维偏移均值 '+num(audit.simulation.independent_pixel_sigma1.mean_model_mm)+' 模型 mm。该数值不能换算为患者误差。'],
 ['患者三维验证 · 缺失','应先核实椎体编号和心动时相，再以独立的同相三维参照测量靶点误差。当前不支持临床定位。']
 ].map(([k,x])=>'<div><strong>'+k+'</strong>'+x+'</div>').join('');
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
 $('frame').value=j;$('xa').value=j;panel();edges();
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
 for(const o of Object.values(D.views))for(const k of ['background','seed','separate','joint','held'])prepare(o,k);
 tables();await Promise.all(pics);show(4);bones();
 $('frame').oninput=()=>select(time());$('xa').oninput=()=>select(+$('xa').value);
 $('prev').onclick=()=>select(time()-1);$('next').onclick=()=>select(time()+1);
 $('play').onclick=()=>{
  if(playing){pause();select(time());return}
  then=performance.now();playing=true;$('play').textContent='Ⅱ　暂停';requestAnimationFrame(step);
 };
 $('s7').oninput=edges;
 for(const k of ['obs','fit','edge','mark','side','model','opacity'])$(k).oninput=()=>{panel();update3D(cursor)};
 for(const k of ['mix','cal','holds','arcs','orig','alt'])$(k).oninput=bones;
 for(const b of document.querySelectorAll('button[data-t]'))b.onclick=()=>{select(+b.dataset.t);$('xray').scrollIntoView()};
 document.body.dataset.ready='true';
 try{await scene()}catch(err){$('scene').textContent='三维渲染不可用。请在支持 WebGL 2 的浏览器中打开本页。';console.error(err)}
}
start().catch(err=>{console.error(err);$('findings').textContent='数据加载失败，请检查本目录的完整性。'});
