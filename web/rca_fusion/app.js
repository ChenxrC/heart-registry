'use strict';
const D=window.FUSION,$=id=>document.getElementById(id);
const bytes=s=>{
 const raw=atob(s),result=new Uint8Array(raw.length);
 for(let i=0;i<raw.length;i++)result[i]=raw.charCodeAt(i);
 return result;
};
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

const floats=s=>new Float32Array(bytes(s).buffer);
const meshBase=floats(D.heart.vertices);
for(const rows of Object.values(D.motion))for(const frame of rows){
 frame.vertices=floats(frame.vertices);
 frame.tangent=floats(frame.tangent);
}
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x)),mix=(a,b,u)=>a+(b-a)*u;
const ease=u=>u*u*(3-2*u),blend=(a,b,u)=>a.map((x,i)=>mix(x,b[i],u));
let t=21,dir=1,playing=true,auto=false,wireDir=1,fraction=.56;
let mode='joint',tick=true,last=0,render3D=()=>{};
const isDR=()=>mode==='s7';
const selected=()=>isDR()?'':$('route').value;
const limits=()=>selected()==='A'?[22,23]:selected()==='B'?[20,22]:[18,24];
const native=()=>Math.round(t);
const showVessels=()=>!isDR()&&$('vessels').checked;
function atIndex(path,i){
 const j=Math.floor(i);
 return blend(path[j],path[Math.min(j+1,path.length-1)],i-j);
}
function pose(sample){
 const lo=Math.floor(sample),hi=Math.ceil(sample),u=sample-lo,w=ease(u);
 const a=D.frames[lo],b=D.frames[hi];
 const path=a.path.map((p,i)=>p.map((x,j)=>mix(x,b.path[i][j],w)
   +u*(1-u)*((1-u)*a.tangent[i][j]-u*b.tangent[i][j])));
 const branches={};
 for(const [name,start] of Object.entries(a.branches)){
  const end=b.branches[name];
  if(!end)continue;
  const root=mix(start.root,end.root,w),origin=atIndex(path,root);
  const points=start.path.map((p,i)=>p.map((x,j)=>origin[j]+
    mix(x-start.path[0][j],end.path[i][j]-end.path[0][j],w)));
  branches[name]={root,path:points};
 }
 return {path,branches};
}
function route(curve,f){
 const side=curve.branches[selected()];
 const path=side?curve.path.slice(0,Math.ceil(side.root)).concat(side.path):curve.path;
 const arc=[0];
 for(let i=1;i<path.length;i++){
  const a=path[i-1],b=path[i];
  arc.push(arc[i-1]+Math.hypot(...b.map((x,j)=>x-a[j])));
 }
 const dist=f*arc.at(-1);
 let i=1;
 while(i<path.length-1&&arc[i]<dist)i++;
 const tip=blend(path[i-1],path[i],(dist-arc[i-1])/(arc[i]-arc[i-1]));
 return {tip,points:path.slice(0,i).concat([tip]),distance:dist};
}
function project(p,camera){
 const delta=p.map((x,i)=>x-camera.source_lps_mm[i]);
 const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
 const sid=dot(camera.detector_center_lps_mm.map((x,i)=>x-camera.source_lps_mm[i]),camera.n_lps);
 const scale=sid/dot(delta,camera.n_lps);
 return [camera.u_lps,camera.v_lps].map((axis,i)=>
   camera.principal_xy_px[i]+scale*dot(delta,axis)/camera.spacing_row_col_mm[1-i]);
}


function image(raw){
 const pixels=bytes(raw),canvas=document.createElement('canvas');
 canvas.width=canvas.height=512;
 const c=canvas.getContext('2d'),im=c.createImageData(512,512);
 for(let j=0;j<pixels.length;j++){
  im.data.fill(pixels[j],j*4,j*4+3);im.data[j*4+3]=255;
 }
 c.putImageData(im,0,0);return canvas;
}
const images=D.shots.map(group=>group.map(image)),mean7=image(D.mean7);
function drawView(id,k,raw,stroke){
 const c=$(id).getContext('2d'),i=native()-18,fr=D.frames[native()];
 c.drawImage(raw,0,0);
 function line(pts,color,width,close=false,dash=[]){
  c.beginPath();c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);
  pts.forEach(([x,y],j)=>j?c.lineTo(x,y):c.moveTo(x,y));
  if(close)c.closePath();c.stroke();c.setLineDash([]);
 }
 function dot([x,y],r,color){
  c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fillStyle=color;c.fill();
  c.lineWidth=1;c.strokeStyle='#213153';c.stroke();
 }
 if($('outline').checked){
  if(stroke)line(D.motion[stroke][i].outline[k],'#5bf2df',2.4,true);
  if(k===0)for(const p of D.edge[i])dot(p,2.8,'#ffe288');
  if(isDR())line(D.manual[i],'#ffdb6a',2.1);
  else if(k===2)line(D.motion.static[i].outline[2],'#ffe484',2,true,[6,6]);
 }
 if(k!==2&&$('project').checked&&showVessels()){
  line(fr.projection[k],'#ff755f',2.7);
  for(const [name,b] of Object.entries(fr.branches)){
   const points=b.projection[k];line(points,'#ffadd6',3);dot(points[0],4,'#ffc6d9');
   c.font='bold 16px system-ui';c.fillStyle='#ffe3ea';c.fillText(name,points[0][0]-13,points[0][1]-8);
  }
  const wire=route(fr,fraction).points.map(p=>project(p.map((x,j)=>x-fr.offset[j]),D.cameras[k]));
  line(wire,'#ffde64',2);dot(wire.at(-1),4.2,'#89fff9');
 }
}
const labels={joint:'联合',xa:'仅 XA',static:'静态',s7:'S7 原拟合'};
const desc={
 joint:'S7 提供形变方式，S1、S2 提供运动时序。正位回投叠在 S7 平均影像上，未与某一帧同步。',
 xa:'相同平均网格仅受两路造影驱动。可暂停，再切回联合模式比较。',
 static:'保留 S7 平均网格，观察右冠与静止表面的相对运动。',
 s7:'逐帧比较人工描边和原有单视角拟合。下图以平均网格为基准，不显示异步右冠。'
};
for(const key of ['static','xa','joint']){
 const row=$('numbers').insertRow(),v=D.comparison[key];
 for(const x of [labels[key],...v.near_rca_px,v.edge_sample_x_px])
  row.insertCell().textContent=typeof x==='number'?x.toFixed(2):x;
}
function plot(){
 const c=$('plot').getContext('2d');
 c.clearRect(0,0,590,152);c.lineWidth=2;
 const x=i=>11+i*94,y=v=>132-v*16;
 for(const d of [0,3,6]){
  c.strokeStyle='#2b4153';c.beginPath();c.moveTo(11,y(d));c.lineTo(575,y(d));c.stroke();
 }
 const series=D.motion[mode];
 c.lineWidth=4;c.beginPath();c.strokeStyle='#64d9cd';
 series.forEach(({rms},i)=>c.lineTo(x(i),y(rms)));c.stroke();
 series.forEach(({rms},i)=>{
  c.fillStyle=i===native()-18?'#ffdc70':'#9cb7ce';c.beginPath();
  c.arc(x(i),y(rms),i===native()-18?9:5,0,2*Math.PI);c.fill();
 });
 c.beginPath();c.lineWidth=2;c.strokeStyle='#ffdc70';
 c.moveTo(x(t-18),8);c.lineTo(x(t-18),144);c.stroke();
}
function refresh(){
 const i=native()-18,dr=isDR(),frame=D.frames[native()];
 $('time').value=t;$('depth').value=fraction*1000;
 $('readout').textContent=(dr?'S7  ':'S1  ')+(dr?t-18:t).toFixed(2);
 $('play').textContent=playing?'暂停':'播放';$('wire').textContent=auto?'停止进退':'自动进退';
 $('percent').textContent=(fraction*100).toFixed(1)+'%';
 $('wireRow').hidden=!showVessels();$('vessels').disabled=dr;$('focus').disabled=dr;
 $('project').disabled=dr;$('wireKey').hidden=!showVessels();$('scale').hidden=!$('heat').checked;
 $('model').textContent=dr?'S7 原始拟合':'全心网格 · '+labels[mode];
 $('scope').textContent=dr?'独立时间轴　/　S7 第 0–6 帧':'XA 时间轴　/　S1 第 18–24 帧　·　S2 第 14–20 帧';
 $('sourceTitle').textContent=dr?'S7 全心原片与人工描边':'双视角造影';
 $('source').textContent=dr?'S7 平均网格对照':'正位投影对照';
 $('detail').textContent=desc[mode];$('label').textContent=dr?'━ 人工描边':'┄ 平均网格';
 $('caption').textContent=dr?'S7　'+i+'　·　静态对照':'S7　·　7 帧平均影像';
 $('f0').textContent=dr?'S7　'+i+'　·　人工':'S1　'+native();
 $('f1').textContent=dr?'S7　'+i+'　·　原拟合':'S2　'+(native()-4);
 $('residual').textContent=dr?'仅显示 S7 时间轴，未叠加异步血管':'主干回投均距　'+frame.mean.map(v=>v.toFixed(2)).join(' / ')+' px';
 $('warning').textContent=dr?'形变参数曾触限':frame.review?'S2 待复核':Math.max(...frame.mean)>6?'偏差较大':'';
 if(dr){
  drawView('v0',2,images[2][i],null);drawView('v1',2,images[2][i],mode);
  drawView('wide',2,images[2][i],'static');
 }else{
  drawView('v0',0,images[0][i],mode);drawView('v1',1,images[1][i],mode);
  drawView('wide',2,mean7,mode);
 }
 plot();render3D();
}
function setRoute(name){
 $('route').value=name;
 const [lo,hi]=limits();$('time').min=lo;$('time').max=hi;t=clamp(t,lo,hi);
 dir=t===hi?-1:1;refresh();
}
function setMode(name){
 mode=name;
 for(const button of document.querySelectorAll('[data-mode]')){
  const ok=button.dataset.mode===mode;
  button.classList.toggle('on',ok);button.setAttribute('aria-pressed',String(ok));
 }
 if(isDR()){auto=false;setRoute('');$('reset').click()}
 refresh();
}
for(const button of document.querySelectorAll('[data-mode]'))button.onclick=()=>setMode(button.dataset.mode);
function stop(){playing=auto=false}
function seek(frame){stop();t=clamp(frame,...limits());refresh()}
$('play').onclick=()=>{playing=!playing;refresh()};
$('time').oninput=e=>seek(+e.target.value);
$('prev').onclick=()=>seek(Math.ceil(t)-1);
$('next').onclick=()=>seek(Math.floor(t)+1);
$('route').onchange=()=>setRoute(selected());
$('hold').onclick=()=>{stop();refresh()};
$('depth').oninput=e=>{auto=false;fraction=e.target.value/1000;refresh()};
$('wire').onclick=()=>{auto=!auto;refresh()};
$('vessels').onchange=()=>{auto=false;refresh()};
for(const id of ['project','outline','net','heat'])$(id).onchange=refresh;
function animate(now){
 const dt=last?Math.min(100,now-last):0;last=now;
 if(tick&&(playing||auto)){
  if(playing){
   const [lo,hi]=limits();t+=dir*dt*+$('speed').value/D.dt;
   if(t>hi||t<lo){t=2*clamp(t,lo,hi)-t;dir*=-1}
  }
  if(auto){
   fraction+=wireDir*dt/6900;
   if(fraction>1||fraction<0){fraction=2*clamp(fraction,0,1)-fraction;wireDir*=-1}
  }
  refresh();
 }
 if(tick)requestAnimationFrame(animate);
}

async function build(){
 const [T,OrbitControls]=await libraries(),host=$('scene');
 const scene=new T.Scene(),cam=new T.PerspectiveCamera(30,1,.1,2000);
 const renderer=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true});
 renderer.setPixelRatio(Math.min(2,devicePixelRatio));host.append(renderer.domElement);
 const controls=new OrbitControls(cam,renderer.domElement);
 controls.minDistance=28;controls.maxDistance=760;
 const vec=p=>new T.Vector3(...p);
 scene.add(new T.HemisphereLight(0xfff6ee,0x7996b6,1.5));
 for(const p of [[2,-4,6],[-3,2,3],[1,3,-2]]){
  const light=new T.DirectionalLight(0xfff4ed,1.85);light.position.copy(vec(p));scene.add(light);
 }
 const surface=new T.BufferGeometry();
 const pos=new T.BufferAttribute(meshBase.slice(),3);
 surface.setAttribute('position',pos);
 const weights=new T.BufferAttribute(new Float32Array(meshBase.length/3),1);
 surface.setAttribute('weight',weights);
 // This CT export has inward winding. Only reverse the display index buffer.
 const index=new Uint32Array(bytes(D.heart.faces).buffer);
 for(let i=0;i<index.length;i+=3){
  const j=index[i];index[i]=index[i+1];index[i+1]=j;
 }
 surface.setIndex(new T.BufferAttribute(index,1));
 const material=new T.ShaderMaterial({
  transparent:false,depthWrite:true,side:T.FrontSide,
  uniforms:{enabled:{value:1}},
  vertexShader:'attribute float weight;varying float w;varying vec3 N,V;void main(){vec4 p=modelViewMatrix*vec4(position,1.);N=normalMatrix*normal;V=-p.xyz;w=weight;gl_Position=projectionMatrix*p;}',
  fragmentShader:`
  uniform float enabled;
  varying float w;
  varying vec3 N,V;
  void main(){
    vec3 n=normalize(N);
    float r=pow(1.-abs(dot(n,normalize(V))),1.7);
    float l=max(0.,dot(n,normalize(vec3(-.45,.8,.55))));
    vec3 a=mix(vec3(.24,.46,.72),vec3(.13,.80,.71),smoothstep(0.,.4,w));
    vec3 b=mix(a,vec3(.99,.8,.40),smoothstep(.35,.73,w));
    vec3 c=mix(b,vec3(.98,.34,.20),smoothstep(.69,1.,w));
    vec3 color=mix(vec3(.78,.38,.41),c,enabled);
    float shine=pow(max(0.,dot(n,normalize(vec3(-.32,.47,1.)))),28.);
    gl_FragColor=vec4(color*(.63+.4*l)+l*.08+r*.21+shine*.19,1.);
  }`
 });
 const heart=new T.Mesh(surface,material);heart.renderOrder=-2;scene.add(heart);
 const net=new T.Mesh(surface,new T.MeshBasicMaterial({wireframe:true,color:0xadd9ec,transparent:true,depthWrite:false,opacity:.115}));
 net.renderOrder=-1;scene.add(net);
 // Parallel transport around successive centreline tangents, with reusable buffers.
 function tube(count,sides,color,opacity,order){
  const g=new T.BufferGeometry(),indices=[];
  const p=new T.BufferAttribute(new Float32Array(count*sides*3),3);
  g.setAttribute('position',p);
  for(let i=0;i<count-1;i++)for(let j=0;j<sides;j++){
   const a=i*sides+j,b=i*sides+(j+1)%sides;
   indices.push(a,b,a+sides,b,b+sides,a+sides);
  }
  g.setIndex(indices);
  const mat=new T.MeshPhongMaterial({color,emissive:order===3?0xe09318:0x290607,
   specular:0xffdfcc,shininess:48,transparent:true,opacity,side:T.DoubleSide,depthWrite:false,depthTest:false});
  const object=new T.Mesh(g,mat);scene.add(object);object.renderOrder=order;object.frustumCulled=false;
  const q=new T.Quaternion(),last=new T.Vector3(),normal=new T.Vector3(),bin=new T.Vector3();
  const axis=new T.Vector3(),vertex=new T.Vector3(),z=new T.Vector3(0,0,1);
  return (points,radius)=>{
   object.visible=!!points;
   if(!points)return;
   if(points.length>count)throw Error('Tube capacity exceeded');
   const pts=points.map(vec);
   for(let i=0;i<pts.length;i++){
    axis.subVectors(pts[Math.min(pts.length-1,i+1)],pts[Math.max(i-1,0)]).normalize();
    if(i===0)normal.crossVectors(axis,Math.abs(axis.z)<.99?z:new T.Vector3(1,0,0)).normalize();
    else normal.applyQuaternion(q.setFromUnitVectors(last,axis)).normalize();
    bin.crossVectors(axis,normal).normalize();last.copy(axis);
    const r=Array.isArray(radius)?radius[i]:radius;
    for(let j=0;j<sides;j++){
     const a=2*Math.PI*j/sides;
     vertex.copy(pts[i]).addScaledVector(normal,r*Math.cos(a)).addScaledVector(bin,r*Math.sin(a));
     p.setXYZ(i*sides+j,vertex.x,vertex.y,vertex.z);
    }
   }
   // Duplicate unused tail rings so the normals at a retreating wire tip stay local.
   const tail=(pts.length-1)*sides*3;
   for(let i=pts.length;i<count;i++)p.array.copyWithin(i*sides*3,tail,tail+sides*3);
   p.needsUpdate=true;g.setDrawRange(0,6*(pts.length-1)*sides);g.computeVertexNormals();
  };
 }
 const trunk=tube(501,20,0xff5046,.48,1),wire=tube(582,10,0xffdb62,1,3);
 const sides={A:tube(81,14,0xff87bf,.72,2),B:tube(81,14,0xff87bf,.72,2)};
 const tip=new T.Mesh(new T.SphereGeometry(.44,16,12),new T.MeshBasicMaterial({color:0x9cffee,transparent:true,depthTest:false}));
 scene.add(tip);tip.renderOrder=4;
 let current;
 function paint(){
  renderer.render(scene,cam);
  for(const name of ['A','B']){
   const el=$(name.toLowerCase()),branch=current?.branches[name];
   if(!branch){el.hidden=true;continue}
   const p=vec(branch.path.at(-1)).project(cam);
   el.hidden=Math.abs(p.x)>.91||Math.abs(p.y)>.92||Math.abs(p.z)>1;
   el.style.left=(p.x+1)*host.clientWidth/2+7+'px';el.style.top=(1-p.y)*host.clientHeight/2-4+'px';
  }
 }
 render3D=()=>{
  current=showVessels()?pose(t):null;
  const lo=Math.floor(t),u=t-lo,w=ease(u);
  const a=D.motion[mode][lo-18],b=D.motion[mode][Math.ceil(t)-18];
  material.uniforms.enabled.value=$('heat').checked?1:0;
  net.visible=$('net').checked;
  let total=0;
  for(let i=0;i<weights.count;i++){
   let dist=0;
   for(let j=3*i;j<3*i+3;j++){
    pos.array[j]=mix(a.vertices[j],b.vertices[j],w)+u*(1-u)*((1-u)*a.tangent[j]-u*b.tangent[j]);
    dist+=(pos.array[j]-meshBase[j])**2;
   }
   total+=dist;weights.array[i]=Math.sqrt(dist)/10;
  }
  $('rms').textContent=Math.sqrt(total/weights.count).toFixed(2);
  weights.needsUpdate=true;pos.needsUpdate=true;surface.computeVertexNormals();
  tip.visible=!!current;
  if(!current){trunk(null);wire(null);sides.A(null);sides.B(null);paint();return}
  trunk(current.path,D.radii);
  for(const name in sides)sides[name](current.branches[name]?.path,.68);
  const guide=route(current,fraction);
  wire(fraction>0?guide.points:null,.29);tip.position.fromArray(guide.tip);paint();
 };
 function preset(close,front=false){
  const c=D.cameras[0];
  cam.up.set(0,0,1);
  controls.target.copy(close?new T.Vector3(-10,160,-719):new T.Vector3(10,129,-729));
  const axis=front?new T.Vector3(.0715,-.9959,.0557):
   close?vec(c.n_lps).negate().addScaledVector(vec(c.u_lps),.32):
   new T.Vector3(.46,-1,.20);
  cam.position.copy(controls.target).addScaledVector(axis.normalize(),(close?220:345)/Math.min(1,cam.aspect));
  controls.update();paint();
 }
 $('front').onclick=()=>preset(false,true);
 function size(){
  const w=host.clientWidth,h=host.clientHeight;
  renderer.setSize(w,h,false);cam.aspect=w/h;cam.updateProjectionMatrix();paint();
 }
 controls.addEventListener('change',paint);
 $('focus').onclick=()=>preset(true);$('reset').onclick=()=>preset(false);
 new ResizeObserver(size).observe(host);size();preset(false);
 $('loading').hidden=true;setMode('joint');requestAnimationFrame(animate);
}
refresh();
build().catch(error=>{$('loading').textContent='三维显示失败，请检查 WebGL 2';console.error(error)});
