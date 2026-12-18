'use strict';
const D=window.RCA,$=id=>document.getElementById(id),path=D.path,arc=D.arc,end=path.length-1;
const L=arc[end],images=[new Image(),new Image()];
let distance=L*.39,direction=0,stamp=0,overlays=true,renderScene=()=>{},active=true;
const clamp=(x,min,max)=>Math.max(min,Math.min(max,x));
function at(s){
 let i=clamp(Math.floor(end*s/L),0,end-1);
 while(i>0&&arc[i]>s)i--;
 while(i<end-1&&arc[i+1]<s)i++;
 return [i,clamp((s-arc[i])/(arc[i+1]-arc[i]),0,1)];
}
function interpolate(p,q,t){return p.map((x,j)=>x+(q[j]-x)*t)}
function reproject(v,p){
 const cam=v.camera,r=p.map((x,k)=>x-cam.source_lps_mm[k]);
 const dot=(a,b)=>a.reduce((sum,x,k)=>sum+x*b[k],0);
 const sid=dot(cam.detector_center_lps_mm.map((x,k)=>x-cam.source_lps_mm[k]),cam.n_lps);
 return [cam.u_lps,cam.v_lps].map((a,j)=>cam.principal_xy_px[j]+sid*dot(a,r)/(dot(cam.n_lps,r)*cam.spacing_row_col_mm[1-j]));
}
function paintViews(){
 const [i,t]=at(distance),xyz=interpolate(path[i],path[i+1],t);
 D.views.forEach((v,k)=>{
  if(!images[k].naturalWidth)return;
  const ctx=$('v'+(k+1)).getContext('2d');
  ctx.drawImage(images[k],0,0);
  if(!overlays)return;
  ctx.lineCap='round';ctx.lineJoin='round';
  function line(points,width,color,dashes=[]){
   ctx.beginPath();ctx.setLineDash(dashes);ctx.strokeStyle=color;ctx.lineWidth=width;
   points.forEach(([x,y])=>ctx.lineTo(x+.5,y+.5));ctx.stroke();
  }
  line(v.trace,5,'#11243399');line(v.trace,3,'#f5fbff',[4,7]);line(v.projection,1.9,'#59edf1');
  const tip=reproject(v,xyz);
  if(distance>0)line([...v.projection.slice(0,i+1),tip],4,'#ffd16a');
  for(const [radius,color] of [[10,'#09202b'],[8,'#57f5ff'],[4,'#f6ffff']]){
   ctx.fillStyle=color;ctx.beginPath();ctx.arc(tip[0]+.5,tip[1]+.5,radius,0,Math.PI*2);ctx.fill();
  }
 });
}
function update(next){
 distance=clamp(next,0,L);
 const fraction=distance/L;
 $('progress').value=Math.round(fraction*10000);
 $('progress').style.setProperty('--pos',fraction*100+'%');
 $('percent').textContent=(fraction*100).toFixed(1)+'%';
 $('mm').textContent=distance.toFixed(1)+' / '+L.toFixed(1)+' mm · 模型';
 $('back').disabled=distance<=0||direction===-1;
 $('play').textContent=distance>=L?'▶ 重播':'▶ 推进';
 $('play').disabled=direction===1;
 $('pause').disabled=direction===0;
 paintViews();renderScene();
}
function move(dir){
 direction=dir;stamp=performance.now();
 if(dir>0&&distance>=L)distance=0;
 if(dir<0&&distance<=0)direction=0;
 update(distance);
}
function seek(d){direction=0;update(d)}
function tick(now){
 if(active&&direction){
  const delta=clamp((now-stamp)/1000,0,.12);
  stamp=now;let next=distance+direction*delta*L*Number($('speed').value)/12;
  if(next>=L||next<=0)direction=$('loop').checked?-direction:0;
  update(next);
 }else if(active&&$('rotate').checked)renderScene();
 requestAnimationFrame(tick);
}
$('play').onclick=()=>move(1);$('back').onclick=()=>move(-1);
$('pause').onclick=()=>move(0);$('zero').onclick=()=>seek(0);
$('progress').oninput=e=>seek(L*e.target.value/10000);
$('overlay').onclick=()=>{
 overlays=!overlays;$('overlay').setAttribute('aria-pressed',String(overlays));
 $('overlay').textContent=overlays?'隐藏叠加':'显示叠加';paintViews();
};
$('about').onclick=()=>{move(0);$('details').showModal()};
$('close').onclick=()=>$('details').close();
document.addEventListener('visibilitychange',()=>{
 active=!document.hidden;if(!active)move(0);
});
window.addEventListener('keydown',e=>{
 if($('details').open||e.target.tagName==='SELECT')return;
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
  e.preventDefault();seek(distance+(e.key==='ArrowLeft'?-1:1)*(e.shiftKey?5:1));
 }
 if(e.code==='Space'&&e.target.tagName!=='BUTTON'){
  e.preventDefault();move(direction?0:1);
 }
});
function pick(points,x,y,limit){
 let best=limit,index=-1;
 points.forEach(([a,b],i)=>{const d=Math.hypot(a-x,b-y);if(d<best){best=d;index=i}});
 if(index>=0)seek(arc[index]);
}
D.views.forEach((v,k)=>{
 images[k].onload=paintViews;images[k].src=v.image;
 $('v'+(k+1)).onclick=e=>{
  const box=e.target.getBoundingClientRect();
  pick(v.projection,(e.clientX-box.left)/box.width*512-.5,(e.clientY-box.top)/box.height*512-.5,24);
 };
 $('mean'+(k+1)).textContent='均距 '+v.metrics.mean_px.toFixed(2)+' px';
 const tr=$('numbers').insertRow();
 for(const col of ['S'+v.series,v.metrics.mean_px.toFixed(2)+' px',v.metrics.p95_px.toFixed(2)+' px'])tr.insertCell().textContent=col;
});
$('shift').textContent=Math.round(D.alternatives[0].relative_shift_mm);
update(distance);requestAnimationFrame(tick);

// Local module URLs allow an offline file:// page without a loopback service.
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
async function libraries(){
 const code=key=>new TextDecoder().decode(bytes(window.LOCAL_3D[key]));
 const url=js=>URL.createObjectURL(new Blob([js],{type:'text/javascript'}));
 const core=url(code('core'));
 const three=url(code('three').replaceAll('./three.core.min.js',core));
 const controls=url(code('controls').replace("from 'three';","from '"+three+"';"));
 try{return [await import(three),(await import(controls)).OrbitControls]}
 finally{[controls,three,core].forEach(x=>URL.revokeObjectURL(x))}
}
async function build(){
 const [T,OrbitControls]=await libraries(), host=$('scene');
 const scene=new T.Scene(),cam=new T.PerspectiveCamera(29,1,.1,1600);
 const renderer=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true});
 renderer.setPixelRatio(Math.min(devicePixelRatio,2));
 host.append(renderer.domElement);
 cam.up.set(0,0,1);
 const controls=new OrbitControls(cam,renderer.domElement);
 controls.enableDamping=false;controls.autoRotateSpeed=.7;
 controls.minDistance=26;controls.maxDistance=530;controls.screenSpacePanning=true;
 const vec=p=>new T.Vector3(...p);
 const pts=path.map(vec), bounds=new T.Box3().setFromPoints(pts),centre=bounds.getCenter(new T.Vector3());
 const lamp=(color,p,strength)=>{
  const sun=new T.DirectionalLight(color,strength);sun.position.copy(vec(p));scene.add(sun);
 };
 scene.add(new T.HemisphereLight(0xfff5ec,0x8fa3c4,1.25));
 lamp(0xfff0d7,[2,-4,6],2.25);lamp(0xffb9ae,[-4,1,3],1.25);lamp(0x9fd9ff,[1,4,-2],1.35);
 const heartGeo=new T.BufferGeometry();
 heartGeo.setAttribute('position',new T.BufferAttribute(new Float32Array(bytes(D.heart.vertices).buffer),3));
 heartGeo.setIndex(new T.BufferAttribute(new Uint32Array(bytes(D.heart.faces).buffer),1));
 heartGeo.computeVertexNormals();
 const heartMaterial=new T.ShaderMaterial({
  transparent:true,depthWrite:false,side:T.FrontSide,
  vertexShader:'varying vec3 N; varying vec3 V; void main(){vec4 p=modelViewMatrix*vec4(position,1.); N=normalMatrix*normal; V=-p.xyz;gl_Position=projectionMatrix*p;}',
  fragmentShader:'varying vec3 N; varying vec3 V; void main(){vec3 n=normalize(N);float r=pow(1.-abs(dot(n,normalize(V))),2.3);float l=max(0.,dot(n,normalize(vec3(-.4,.8,.5))));gl_FragColor=vec4(vec3(.27,.47,.59)+l*.10+r*.14,.045+.17*r+.055*l);}'
 });
 const heart=new T.Mesh(heartGeo,heartMaterial);heart.renderOrder=-5;scene.add(heart);
 // Parallel transport avoids Frenet flips as the curvature changes sign.
 const normals=[],bins=[];
 let last,normal;
 for(let i=0;i<=end;i++){
  const tangent=pts[Math.min(end,i+1)].clone().sub(pts[Math.max(i-1,0)]).normalize();
  if(i===0)normal=tangent.clone().cross(new T.Vector3(0,0,1)).normalize();
  else normal.applyQuaternion(new T.Quaternion().setFromUnitVectors(last,tangent)).normalize();
  normals.push(normal.clone());bins.push(tangent.clone().cross(normal).normalize());last=tangent;
 }
 function sweep(radii,sides){
  const positions=[],faces=[];
  for(let i=0;i<=end;i++){
   for(let j=0;j<sides;j++){
    const angle=2*Math.PI*j/sides;
    const v=pts[i].clone().addScaledVector(normals[i],radii[i]*Math.cos(angle)).addScaledVector(bins[i],radii[i]*Math.sin(angle));
    positions.push(v.x,v.y,v.z);
    if(i<end){
     const a=i*sides+j,b=i*sides+(j+1)%sides;
     faces.push(a,b,a+sides,b,b+sides,a+sides);
    }
   }
  }
  const geo=new T.BufferGeometry();
  geo.setAttribute('position',new T.Float32BufferAttribute(positions,3));
  geo.setIndex(faces);geo.computeVertexNormals();return geo;
 }
 const tube=sweep(D.radii,32);
 const wall=new T.Mesh(tube,new T.MeshPhongMaterial({color:0xe95552,specular:0xffccc2,shininess:42,transparent:true,opacity:.39,side:T.DoubleSide,depthWrite:false}));
 wall.renderOrder=1;scene.add(wall);
 const rim=new T.Mesh(tube,new T.ShaderMaterial({
  transparent:true,depthWrite:false,
  vertexShader:heartMaterial.vertexShader,
  fragmentShader:'varying vec3 N;varying vec3 V;void main(){float x=1.-abs(dot(normalize(N),normalize(V)));gl_FragColor=vec4(1.,.45,.35,.89*pow(x,1.65));}'
 }));
 rim.renderOrder=2;scene.add(rim);
 for(const i of [0,end]){
  const ring=new T.Mesh(new T.TorusGeometry(D.radii[i],.095,8,48),new T.MeshBasicMaterial({color:0xff9e88}));
  ring.position.copy(pts[i]);ring.quaternion.setFromUnitVectors(new T.Vector3(0,0,1),normals[i].clone().cross(bins[i]));
  scene.add(ring);
 }
 const ghosts=D.alternatives.map((v,i)=>{
  const g=new T.BufferGeometry().setFromPoints(v.points.map(vec));
  const line=new T.Line(g,new T.LineDashedMaterial({color:i?0xc5b4ff:0x76d1c3,dashSize:1.6,gapSize:1,transparent:true,opacity:.9}));
  line.computeLineDistances();scene.add(line);return line;
 });
 const wire=sweep(path.map(()=>D.quality.wire_radius_mm),12);
 const gold=new T.MeshPhongMaterial({color:0xffdb63,emissive:0xe09d20,specular:0xfffdda,shininess:50,transparent:true,opacity:1});
 const shaft=new T.Mesh(wire,gold);shaft.renderOrder=3;scene.add(shaft);
 const tip=new T.Mesh(new T.SphereGeometry(D.quality.tip_radius_mm,20,16),new T.MeshBasicMaterial({color:0x82feff,transparent:true}));
 tip.renderOrder=4;scene.add(tip);
 const label=(el,p,dx,dy)=>{
  const q=p.clone().project(cam);
  el.hidden=Math.abs(q.x)>1||Math.abs(q.y)>1||Math.abs(q.z)>1;
  el.style.left=((q.x+1)*host.clientWidth/2+dx)+'px';
  el.style.top=((1-q.y)*host.clientHeight/2+dy)+'px';
 };
 let guard=false;
 function draw(){
  if(guard)return;
  guard=true;
  if(controls.autoRotate)controls.update();
  const [i,t]=at(distance);
  wire.setDrawRange(0,Math.min(end,Math.round(i+t))*72);
  tip.position.lerpVectors(pts[i],pts[i+1],t);
  heart.visible=$('heart').checked;
  ghosts.forEach(o=>o.visible=$('depth').checked);
  $('depthHint').hidden=!$('depth').checked;
  renderer.render(scene,cam);
  label($('startLabel'),pts[0],8,-24);label($('endLabel'),pts[end],4,24);label($('tip'),tip.position,0,0);
  guard=false;
 }
 function rotate(){
  controls.autoRotate=$('rotate').checked;
  if(controls.autoRotate)document.querySelectorAll('[data-preset]').forEach(b=>b.classList.remove('active'));
  draw();
 }
 function manual(){
  $('rotate').checked=false;controls.autoRotate=false;
  document.querySelectorAll('[data-preset]').forEach(b=>b.classList.remove('active'));
 }
 function preset(key){
  manual();const view=key==='s1'?D.views[0]:key==='s2'?D.views[1]:null;
  const axis=view?vec(view.camera.n_lps).negate():vec(key==='side'?[1,.08,.08]:[.42,-1,.52]).normalize();
  cam.up.copy(view?vec(view.camera.v_lps).negate():new T.Vector3(0,0,1));
  if(key==='full'){
   $('heart').checked=true;
   heartGeo.computeBoundingBox();heartGeo.boundingBox.getCenter(controls.target);
  }else controls.target.copy(centre);
  const range=key==='full'?Math.max(337,337/cam.aspect):Math.max(151,188/cam.aspect);
  cam.position.copy(controls.target).addScaledVector(axis,range);cam.lookAt(controls.target);controls.update();
  document.querySelector('[data-preset="'+key+'"]').classList.add('active');draw();
 }
 let down;
 host.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY]});
 host.addEventListener('pointerup',e=>{
  if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4)return;
  const r=host.getBoundingClientRect();
  pick(pts.map(p=>{const q=p.clone().project(cam);return [(q.x+1)*r.width/2,(1-q.y)*r.height/2]}),e.clientX-r.left,e.clientY-r.top,18);
 });
 controls.addEventListener('start',manual);
 controls.addEventListener('change',draw);
 $('heart').onchange=draw;$('depth').onchange=draw;$('rotate').onchange=rotate;
 $('reset').onclick=()=>preset('home');
 document.querySelectorAll('[data-preset]').forEach(b=>b.onclick=()=>preset(b.dataset.preset));
 function resize(){
  const w=host.clientWidth,h=host.clientHeight;if(!w||!h)return;
  cam.aspect=w/h;cam.updateProjectionMatrix();renderer.setSize(w,h,false);
  const selected=document.querySelector('[data-preset].active');
  if(selected)preset(selected.dataset.preset);else draw();
 }
 renderScene=draw;new ResizeObserver(resize).observe(host);resize();
 $('engine').textContent='RCA · 3D';
}
build().catch(error=>{
 console.error(error);$('error').hidden=false;
 $('error').textContent='三维渲染不可用，请使用支持 WebGL 2 的浏览器。右侧原片回投仍可播放。';
});
