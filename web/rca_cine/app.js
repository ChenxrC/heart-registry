'use strict';
const D=window.RCA,C=window.CINE,$=id=>document.getElementById(id),end=D.path.length-1;
const clamp=(x,min,max)=>Math.max(min,Math.min(max,x));
const bytes=s=>{
 const raw=atob(s),result=new Uint8Array(raw.length);
 for(let i=0;i<raw.length;i++)result[i]=raw.charCodeAt(i);
 return result;
};
const panes=C.map((v,k)=>{
 const ctx=$('v'+(k+1)).getContext('2d',{alpha:false});
 const pixels=bytes(v.raw);
 if(pixels.length!==512*512*v.count)throw Error('Native cine size mismatch');
 delete v.raw;
 const tr=$('numbers').insertRow();
 for(const col of ['S'+v.series+' · '+v.first+'–'+v.last,v.static_mean_px.toFixed(2)+' px',v.fit_mean_px.toFixed(2)+' px'])tr.insertCell().textContent=col;
 return {ctx,pixels,bitmap:ctx.createImageData(512,512),shown:-1,index:v.reference,time:v.reference,sample:v.reference,reverse:false};
});
let driver=0,curve=null,path=D.path,arc=D.arc,L=arc[end],distance=L*.28;
let direction=1,playing=true,stamp=0,overlays=true,renderScene=()=>{},active=true;
let resumeState=null;
const segment=()=>$('scope').value!=='all';
const smoothing=()=>$('smooth').checked;

function selectFrame(sampled=false){
 const smooth=smoothing();
 if(!sampled)panes.forEach((pane,k)=>sampleClock(pane,C[k],smooth,$('scope').value==='bounce'));
 if(pairing){
  panes[1].index=panes[0].index+pairing.lag;
  panes[1].sample=panes[0].sample+pairing.lag;
 }
 const fraction=distance/L,v=C[driver],{index,sample,reverse}=panes[driver];
 const joint=jointSet();
 curve=joint?poseAt(joint,panes[0].sample):poseAt(v,sample);
 if(curve){
  path=curve.path;arc=curve.arc;L=arc[end];distance=L*fraction;
 }
 $('unsupported').hidden=!!curve;
 $('viewport').classList.toggle('raw',!curve);
 const inBetween=curve?.interpolated;
 const number=inBetween?sample.toFixed(2):String(index);
 $('driverLabel').textContent='S'+v.series+' · '+(!curve?'仅原片':inBetween?'插值 '+number:'原帧 '+index);
 const info=$('pairInfo');
 info.hidden=!joint;
 if(joint){
  const key=jointKey();
  $('driverLabel').textContent='联合 · '+(inBetween?'插值 ':'帧 ')+panes[0].sample.toFixed(inBetween?2:0);
  const marks=key.used.join(' ').toUpperCase()||'仅主干';
  const warn=Math.max(...key.mean)>6;
  info.classList.toggle('warn',warn);
  info.textContent='S2 拟合 '+key.s2.toFixed(2)+'　·　'+marks+(warn?'　·　偏差较大':'');
 }
 const [lo,hi]=boundsFor(v);
 const timeline=$('timeline');
 if(!sampled){
  timeline.min=lo;timeline.max=hi;timeline.step=smooth?'.01':'1';
  document.querySelectorAll('[data-source]').forEach(b=>{
   const enabled=+b.dataset.source===(joint?2:driver);
   b.classList.toggle('active',enabled);b.setAttribute('aria-pressed',String(enabled));
  });
 }
 timeline.value=sample;
 timeline.style.setProperty('--pos',100*(sample-lo)/(hi-lo)+'%');
 $('frame').textContent=comparing()?'S1  帧 '+panes[0].index+'　'+(pairing?'↔':'·')+'　S2  帧 '+panes[1].index:(reverse?'◀ ':'▶ ')+number;
 $('timing').textContent=comparing()?(pairing?'第 '+(panes[0].index-pairing.first+1)+' / '+pairing.count+' 对':'独立播放'):(sample*v.dt/1000).toFixed(2)+' s　'+lo+'–'+hi+' 帧';
 drawPhasePlot();
}
function at(s,lengths=arc){
 let i=clamp(Math.floor(end*s/lengths[end]),0,end-1);
 while(i>0&&lengths[i]>s)i--;
 while(i<end-1&&lengths[i+1]<s)i++;
 return [i,clamp((s-lengths[i])/(lengths[i+1]-lengths[i]),0,1)];
}
function interpolate(p,q,t){return p.map((x,j)=>x+(q[j]-x)*t)}
function reproject(v,p){
 const cam=v.camera,r=p.map((x,k)=>x-cam.source_lps_mm[k]);
 const dot=(a,b)=>a.reduce((sum,x,k)=>sum+x*b[k],0);
 const sid=dot(cam.detector_center_lps_mm.map((x,k)=>x-cam.source_lps_mm[k]),cam.n_lps);
 return [cam.u_lps,cam.v_lps].map((a,j)=>cam.principal_xy_px[j]+sid*dot(a,r)/(dot(cam.n_lps,r)*cam.spacing_row_col_mm[1-j]));
}
function paintViews(){
 panes.forEach((pane,k)=>{
  const {ctx,pixels,bitmap,index}=pane,f=C[k].frames[index],key=jointKey(),driving=!!key||k===driver;
  const fraction=!comparing()&&driving&&f&&overlays?distance/L:0;
  const changed=pane.shown!==index||pane.driving!==driving||pane.overlays!==overlays;
  if(!changed&&Math.abs(fraction-pane.fraction)<1e-10)return;
  pane.fraction=fraction;pane.driving=driving;pane.overlays=overlays;
  if(pane.shown!==index){
   const base=index*512*512;
   for(let j=0,h=0;j<512*512;j++,h+=4){
    bitmap.data[h]=bitmap.data[h+1]=bitmap.data[h+2]=pixels[base+j];bitmap.data[h+3]=255;
   }
   pane.shown=index;
  }
  const marks=phase.observations[k][index];
  if(changed){
   const figure=ctx.canvas.parentElement;
   figure.dataset.driving=String(driving);
   figure.querySelector('figcaption').textContent='S'+(k+1)+' · 原帧 '+index+(comparing()?'':key?'　联合':driving?'　驱动':pairing?'　配对':'　独立');
   $('mean'+(k+1)).textContent=!f?'仅原片':(f.review?'待复核 · ':'')+
       (comparing()?(marks?.b?'A–B '+marks.span_px.toFixed(0)+' px':'缺少 B'):
       key?'均距 '+key.mean[k].toFixed(2)+' px':driving?'均距 '+f.mean.toFixed(2)+' px':pairing?'期相候选':'未同步');
  }
  ctx.putImageData(bitmap,0,0);
  if(!overlays||!f)return;
  if(comparing()){markBranches(ctx,marks);return}
  ctx.lineCap='round';ctx.lineJoin='round';
  function line(points,width,color,dashes=[]){
   ctx.beginPath();ctx.setLineDash(dashes);ctx.strokeStyle=color;ctx.lineWidth=width;
   points.forEach(([x,y])=>ctx.lineTo(x+.5,y+.5));ctx.stroke();ctx.setLineDash([]);
  }
  line(f.trace,4,'#11243388');line(f.trace,3,'#f5fbff',[4,7]);
  if(!driving)return;
  const pose=key||f,projection=key?key.projection[k]:f.projection;
  line(projection,1.9,'#59edf1');
  const [i,t]=at(distance/L*pose.arc[end],pose.arc);
  const tip=reproject(D.views[k],interpolate(pose.path[i],pose.path[i+1],t));
  if(distance>0)line([...projection.slice(0,i+1),tip],4,'#ffd16a');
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
 $('mm').textContent=curve?distance.toFixed(1)+' / '+L.toFixed(1)+' mm · 模型':'等待主干片段';
 $('back').disabled=distance<=0||direction===-1||!curve;
 $('play').textContent=distance>=L?'▶ 重播':'▶ 推进';
 $('play').disabled=direction===1||!curve;
 $('pause').disabled=direction===0;
 $('run').textContent=playing?'Ⅱ 暂停':'▶ 播放';
 $('hold').textContent=playing||direction?'全部暂停':'继续播放';
 document.body.classList.toggle('paused',!playing);
 paintViews();if(!comparing())renderScene();
}
function move(dir){
 direction=dir;
 if(dir>0&&distance>=L)distance=0;
 if(dir<0&&distance<=0)direction=0;
 update(distance);
}
function seek(d){direction=0;update(d)}
function advance(ms){
 const reflect=$('scope').value==='bounce',smooth=smoothing();
 let changed=false;
 for(const [k,pane] of panes.entries()){
  const v=C[k],previous=pane.sample;
  if(!pairing||k===0)advanceClock(pane,...boundsFor(v),ms/v.dt,reflect);
  if(k===0)pairClocks(0);
  sampleClock(pane,v,smooth,reflect);
  if(pane.sample!==previous)changed=true;
 }
 if(changed)selectFrame(true);
 return changed;
}
function tick(now){
 const delta=stamp?clamp(now-stamp,0,100):0;stamp=now;
 if(active){
  const changed=playing&&advance(delta*Number($('rate').value));
  if(direction&&curve){
   const next=distance+direction*delta*L*Number($('speed').value)/12000;
   if(next>=L||next<=0)direction=$('loop').checked?-direction:0;
   update(next);
  }else if(changed)update(distance);
  else if(!comparing()&&$('rotate').checked)renderScene();
 }
 requestAnimationFrame(tick);
}
function showFrame(index){
 playing=false;
 const v=C[driver],pane=panes[driver],[lo,hi]=boundsFor(v);
 if(index<lo)index=hi;
 if(index>hi)index=lo;
 if(!smoothing()||!v.frames[Math.floor(index)]||!v.frames[Math.ceil(index)])index=Math.round(index);
 pane.time=index;
 if(index===hi||index===lo)pane.reverse=index===hi&&$('scope').value==='bounce';
 pairClocks(driver);
 selectFrame();update(distance);
}
function stepFrame(dir){
 const t=panes[driver].sample;
 showFrame(dir<0?Math.ceil(t)-1:Math.floor(t)+1);
}
function selectDriver(k){
 wantJoint=k===2;driver=wantJoint?0:k;
 refreshMethod();selectFrame();update(distance);
}
function hold(){
 if(playing||direction){
  resumeState=[playing,direction];playing=false;direction=0;
 }else{
  [playing,direction]=resumeState||[true,0];resumeState=null;
 }
 update(distance);
}
$('hold').onclick=hold;
$('run').onclick=()=>{playing=!playing;update(distance)};
$('timeline').oninput=e=>showFrame(Number(e.target.value));
$('prev').onclick=()=>stepFrame(-1);
$('next').onclick=()=>stepFrame(1);
$('smooth').onchange=()=>{
 panes.forEach(pane=>{pane.time=pane.index});
 selectFrame();update(distance);
};
$('scope').onchange=()=>{
 if(!segment()){$('match').value='free';pairing=null}
 panes.forEach((pane,k)=>{
  const [lo,hi]=boundsFor(C[k]);
  pane.time=segment()?clamp(pane.time,lo,hi):0;pane.reverse=false;
 });
 applyMatch();
};
document.querySelectorAll('[data-source]').forEach(b=>b.onclick=()=>selectDriver(+b.dataset.source));
$('play').onclick=()=>move(1);$('back').onclick=()=>move(-1);
$('pause').onclick=()=>move(0);$('zero').onclick=()=>seek(0);
$('progress').oninput=e=>seek(L*e.target.value/10000);
$('overlay').onclick=()=>{
 overlays=!overlays;$('overlay').setAttribute('aria-pressed',String(overlays));
 $('overlay').textContent=overlays?'隐藏叠加':'显示叠加';paintViews();
};
$('about').onclick=()=>{if(playing||direction)hold();$('details').showModal()};
$('close').onclick=()=>$('details').close();
document.addEventListener('visibilitychange',()=>{active=!document.hidden;stamp=0});
window.addEventListener('keydown',e=>{
 if($('details').open||e.target.tagName==='SELECT')return;
 if((e.key==='ArrowLeft'||e.key==='ArrowRight')&&e.target.tagName!=='INPUT'){
  e.preventDefault();stepFrame(e.key==='ArrowLeft'?-1:1);
 }
 if(e.code==='Space'&&e.target.tagName!=='BUTTON'&&e.target.type!=='checkbox'){
  e.preventDefault();hold();
 }
});
function pick(points,x,y,limit,lengths=arc){
 if(!curve)return;
 let best=limit,index=-1;
 points.forEach(([a,b],i)=>{const d=Math.hypot(a-x,b-y);if(d<best){best=d;index=i}});
 if(index>=0)seek(lengths[index]/lengths[end]*L);
}
panes.forEach(({ctx},k)=>{
 ctx.canvas.onclick=e=>{
  if(comparing())return;
  if(!useJoint()&&k!==driver){selectDriver(k);return}
  if(!curve)return;
  const box=e.target.getBoundingClientRect();
  const key=jointKey(),native=key||C[k].frames[panes[k].index];
  pick(key?key.projection[k]:native.projection,(e.clientX-box.left)/box.width*512-.5,(e.clientY-box.top)/box.height*512-.5,24,native.arc);
 };
});
initPairing();requestAnimationFrame(tick);

// Local module URLs allow an offline file:// page without a loopback service.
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
 const pts=path.map(vec),bounds=new T.Box3();
 for(const v of [...C,...Object.values(window.JOINT).flatMap(row=>[row.fixed,row.warp])])
  for(const f of Object.values(v.frames))for(const p of f.path)bounds.expandByPoint(vec(p));
 const centre=bounds.getCenter(new T.Vector3());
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
 function sweep(sides){
  const positions=new Float32Array((end+1)*sides*3),faces=[];
  for(let i=0;i<end;i++)for(let j=0;j<sides;j++){
   const a=i*sides+j,b=i*sides+(j+1)%sides;
   faces.push(a,b,a+sides,b,b+sides,a+sides);
  }
  const geo=new T.BufferGeometry();
  geo.setAttribute('position',new T.BufferAttribute(positions,3));
  geo.setIndex(faces);return geo;
 }
 const tube=sweep(32),wire=sweep(12);
 const wall=new T.Mesh(tube,new T.MeshPhongMaterial({color:0xe95552,specular:0xffccc2,shininess:42,transparent:true,opacity:.39,side:T.DoubleSide,depthWrite:false}));
 wall.renderOrder=1;scene.add(wall);
 const rim=new T.Mesh(tube,new T.ShaderMaterial({
  transparent:true,depthWrite:false,
  vertexShader:heartMaterial.vertexShader,
  fragmentShader:'varying vec3 N;varying vec3 V;void main(){float x=1.-abs(dot(normalize(N),normalize(V)));gl_FragColor=vec4(1.,.45,.35,.89*pow(x,1.65));}'
 }));
 rim.renderOrder=2;scene.add(rim);
 const rings=[0,end].map(i=>{
  const ring=new T.Mesh(new T.TorusGeometry(D.radii[i],.095,8,48),new T.MeshBasicMaterial({color:0xff9e88}));
  scene.add(ring);return ring;
 });
 const ghost=new T.Line(new T.BufferGeometry().setFromPoints(D.path.map(vec)),
   new T.LineDashedMaterial({color:0xc5b4ff,dashSize:1.6,gapSize:1,transparent:true,opacity:.9}));
 ghost.computeLineDistances();scene.add(ghost);
 let displayed=null;
 function reshape(){
  if(displayed===curve)return;
  displayed=curve;
  for(const object of [wall,rim,shaft,tip,...rings])object.visible=!!curve;
  if(!curve)return;
  for(let i=0;i<=end;i++)pts[i].fromArray(path[i]);
  const last=new T.Vector3(),normal=new T.Vector3(),bin=new T.Vector3(),tangent=new T.Vector3();
  const q=new T.Quaternion(),z=new T.Vector3(0,0,1),vertex=new T.Vector3();
  function ringAt(i,geo,sides,radius){
   for(let j=0;j<sides;j++){
    const a=2*Math.PI*j/sides;
    vertex.copy(pts[i]).addScaledVector(normal,radius*Math.cos(a)).addScaledVector(bin,radius*Math.sin(a));
    geo.attributes.position.setXYZ(i*sides+j,vertex.x,vertex.y,vertex.z);
   }
  }
  for(let i=0;i<=end;i++){
   tangent.subVectors(pts[Math.min(end,i+1)],pts[Math.max(0,i-1)]).normalize();
   if(i===0)normal.crossVectors(tangent,Math.abs(tangent.z)<.99?z:new T.Vector3(1,0,0)).normalize();
   else normal.applyQuaternion(q.setFromUnitVectors(last,tangent)).normalize();
   bin.crossVectors(tangent,normal).normalize();last.copy(tangent);
   ringAt(i,tube,32,D.radii[i]);ringAt(i,wire,12,D.quality.wire_radius_mm);
   if(i===0||i===end){
    const ring=rings[i===0?0:1];ring.position.copy(pts[i]);ring.quaternion.setFromUnitVectors(z,tangent);
   }
  }
  for(const geo of [tube,wire]){
   geo.attributes.position.needsUpdate=true;geo.computeVertexNormals();geo.computeBoundingSphere();
  }
 }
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
  if(guard||comparing())return;
  guard=true;
  if(controls.autoRotate)controls.update();
  reshape();
  const [i,t]=at(distance);
  wire.setDrawRange(0,Math.min(end,Math.round(i+t))*72);
  tip.position.lerpVectors(pts[i],pts[i+1],t);
  heart.visible=$('heart').checked;
  ghost.visible=!!curve&&$('depth').checked;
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
  const range=key==='full'?Math.max(337,337/cam.aspect):Math.max(175,208/cam.aspect);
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
