'use strict';
const D=window.SURFACE,$=id=>document.getElementById(id);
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
for(const frame of Object.values(D.arc)){
 frame.delta=floats(frame.delta);frame.tangent=floats(frame.tangent);
}
const meshBase=floats(D.heart.vertices);
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x)),mix=(a,b,u)=>a+(b-a)*u;
const ease=u=>u*u*(3-2*u), blend=(a,b,u)=>a.map((x,i)=>mix(x,b[i],u));
let full=false,t=22,dir=1,playing=true,auto=false,wireDir=1,fraction=.61,early=false,marking=false;
let tick=true,last=0,render3D=()=>{};
const annotations=[];
const selected=()=>$('route').value;
const limits=()=>full?[0,30]:selected()==='A'?[22,23]:selected()==='B'?[20,22]:[18,24];
const native=()=>early?2:Math.round(t);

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

const images=D.shots.map(group=>Object.fromEntries(Object.entries(group).map(([i,raw])=>{
 const pixels=bytes(raw),canvas=document.createElement('canvas');
 canvas.width=canvas.height=512;
 const c=canvas.getContext('2d'),im=c.createImageData(512,512);
 for(let j=0;j<pixels.length;j++){
  im.data.fill(pixels[j],j*4,j*4+3);im.data[j*4+3]=255;
 }
 c.putImageData(im,0,0);
 return [i,canvas];
})));
const crop=[0,64,170,200];
function plotMotion(c){
 c.fillStyle='#0c1723';c.fillRect(0,0,512,512);c.textAlign='left';
 function text(x,y,s,color='#9fb6ca',size=17){
  c.fillStyle=color;c.font=size+'px "Microsoft YaHei",sans-serif';c.fillText(s,x,y);
 }
 text(30,87,'弧线水平位移  /  px','#eff6ff',22);
 text(30,123,'● 扣背景后','#62ebcd');text(179,123,'● 原片位移','#f7c278');
 const X=i=>53+i*14,Y=v=>200-4.5*v;
 for(const v of [10,0,-10,-20,-30,-40]){
  c.strokeStyle='#25394c';c.beginPath();c.moveTo(53,Y(v));c.lineTo(473,Y(v));c.stroke();
  text(12,Y(v)+5,String(v),'#8ba2b9',15);
 }
 for(let i=0;i<=30;i+=5)text(X(i)-6,422,String(i));
 for(const raw of [1,0]){
  const color=raw?'#f7c278':'#62ebcd';
  const y=i=>Y(D.arc[i].dx+raw*D.arc[i].shift[0]);
  c.beginPath();c.lineWidth=2.4;c.strokeStyle=color;
  for(let i=0;i<=30;i++)c.lineTo(X(i),y(i));
  c.stroke();
  const i=native();c.fillStyle=color;c.beginPath();c.arc(X(i),y(i),5,0,Math.PI*2);c.fill();
 }
 c.beginPath();c.strokeStyle='#d0e2fa';c.lineWidth=1;c.moveTo(X(native()),145);c.lineTo(X(native()),399);c.stroke();
 text(29,464,'相隔 7 帧的位移相关系数为 0.63。','#c2d3e6',18);
 text(29,493,'重复运动不能确认弧线的解剖身份。');
}
function drawEvidence(id,k,zoom){
 const i=native(),n=i-4*k,canvas=$(id),c=canvas.getContext('2d'),a=D.arc[i];
 c.resetTransform();c.clearRect(0,0,canvas.width,canvas.height);
 if(full&&k===1){plotMotion(c);return}
 if(early&&k===1){
  c.fillStyle='#96aabd';c.font='19px "Microsoft YaHei"';
  c.textAlign='center';c.fillText('早期帧仅作 S1 对照',256,260);return;
 }
 if(zoom){c.scale(2,2);c.translate(-crop[0],-crop[1])}
 c.drawImage(images[k][n],0,0);
 const line=(points,color,width,dash=[])=>{
  c.strokeStyle=color;c.setLineDash(dash);c.lineWidth=width;c.beginPath();
  points.forEach(([x,y],j)=>j?c.lineTo(x,y):c.moveTo(x,y));c.stroke();c.setLineDash([]);
 };
 const dot=([x,y],r,color)=>{
  c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fillStyle=color;c.fill();
  c.strokeStyle='#162330';c.lineWidth=.7;c.stroke();
 };
 if(!zoom&&!early&&!full&&$('project').checked){
  const frame=D.frames[i];
  line(frame.projection[k],'#ff7569',2.5);
  for(const [name,b] of Object.entries(frame.branches)){
   const pts=b.projection[k];
   line(pts,'#ff9bd6',2.8);dot(pts[0],4,'#ffd6ec');
   c.fillStyle='#ffe7fa';c.font='bold 16px system-ui';c.fillText(name,pts[0][0]-15,pts[0][1]-9);
  }
  const wire=route(frame,fraction).points.map(p=>project(p,D.cameras[k]));
  line(wire,'#ffda57',1.9);dot(wire.at(-1),4.5,'#9dfff1');
 }
 if(k===0&&$('outline').checked){
  const [dx,dy]=a.shift;
  const contour=xs=>xs.map((x,j)=>[x+dx,D.outline.y[j]+dy]);
  if(!zoom){
   c.strokeStyle='#ff7669';c.lineWidth=1.4;c.setLineDash([6,4]);
   c.strokeRect(D.roi[0]+dx,D.roi[1]+dy,D.roi[2],D.roi[3]);c.setLineDash([]);
  }
  if($('drive').checked&&!early)line(contour(a.contour),'#ffcf51',zoom?1.2:1.8);
  line(contour(D.outline.base),'#c8afff',zoom?1.15:2,[4,4]);
  for(const p of a.points)dot(p,zoom?1.65:2.5,'#63ffdb');
 }
 for(const p of annotations)if(p.series===k+1&&p.frame===n)dot(p.xy,zoom?2:3.4,'white');
}
function refresh(){
 const i=native(),a=D.arc[i],frame=D.frames[i];
 $('time').value=t;$('depth').value=fraction*1000;
 $('percent').textContent=(100*fraction).toFixed(1)+'%';
 $('clock').textContent=early?'早期对照':'S1 · '+t.toFixed(2);
 $('f0').textContent='S1　'+i;$('f1').textContent=full?'S1　0–30 帧':early?'未配对':'S2　'+(i-4);
 $('bg').textContent=a.shift[0];$('dx').textContent=a.dx.toFixed(1);
 $('valid').textContent=a.points.length+'/10';
 $('error').textContent=full?'S1 全段 · 仅网格运动，未外推血管':early?'仅看早期弧线，三维暂停':'主干平均回投距离　'+frame.mean.map(x=>x.toFixed(2)).join(' / ')+' px';
 $('warn').textContent=full||early?'':frame.review?'S2 待复核':Math.max(...frame.mean)>6?'偏差较大':'';
 $('modeTitle').textContent=full?'S1 原片':'双视角原片';
 $('full').textContent=full?'返回双视角':'S1 全段 · 31 帧';
 $('projectLabel').hidden=full;$('early').hidden=full;
 for(const key of ['wire','depth','route'])$(key).disabled=full||early;
 $('percent').hidden=full||early;
 $('play').textContent=playing?'暂停':'播放';
 $('wire').textContent=auto?'停止进退':'自动进退';
 $('early').textContent=early?'回到配对帧':'查看早期帧 2';
 $('mark').textContent=marking?'结束点选':'开始点选';
 $('mark').classList.toggle('on',marking);document.body.classList.toggle('marking',marking);
 $('count').textContent=annotations.length+' 个点';
 $('undo').disabled=$('save').disabled=!annotations.length;
 $('state').textContent=early?'三维停留于 S1 '+t.toFixed(2):
  ($('mesh').checked?($('drive').checked?'局部网格运动':'静态 CT'):'仅显示血管')+
  '　·　'+(full?'全段':selected()?'侧支 '+selected():'主干')+'　·　'+(t===i?'原帧':'插值');
 drawEvidence('v0',0,false);drawEvidence('v1',1,false);drawEvidence('crop',0,true);
 render3D();
}
function stop(){playing=auto=false}
function setRoute(name){
 $('route').value=name;const [lo,hi]=limits();
 $('time').min=lo;$('time').max=hi;
 t=clamp(t,lo,hi);dir=t===hi?-1:1;early=false;
}
function setFull(on){
 stop();full=on;early=false;setRoute('');refresh();
}
$('full').onclick=()=>setFull(!full);
function seek(frame){
 stop();early=false;t=clamp(marking?Math.round(frame):frame,...limits());refresh();
}
$('play').onclick=()=>{if(marking)$('mark').click();playing=!playing;early=false;refresh()};
$('time').oninput=e=>seek(+e.target.value);
$('prev').onclick=()=>seek(Math.ceil(t)-1);
$('next').onclick=()=>seek(Math.floor(t)+1);
$('route').onchange=()=>{setRoute(selected());refresh()};
$('ref').onclick=()=>{seek(22)};
$('early').onclick=()=>{stop();early=!early;refresh()};
$('hold').onclick=()=>{stop();refresh()};
$('depth').oninput=e=>{auto=false;fraction=e.target.value/1000;refresh()};
$('wire').onclick=()=>{if(marking)$('mark').click();auto=!auto;refresh()};
for(const id of ['project','outline','mesh','drive'])$(id).onchange=refresh;
$('mark').onclick=()=>{
 stop();marking=!marking;
 if(marking){
  t=Math.round(t);
  for(const key of ['project','outline']){
   $(key).dataset.previous=String($(key).checked);$(key).checked=false;
  }
 }else for(const key of ['project','outline'])$(key).checked=$(key).dataset.previous==='true';
 refresh();
};
for(const [id,k] of [['v0',0],['v1',1],['crop',0]]){
 $(id).onclick=e=>{
  if(!marking||((full||early)&&k===1))return;
  const b=$(id).getBoundingClientRect(),r=id==='crop'?crop:[0,0,512,512];
  const xy=[(e.clientX-b.left)/b.width,(e.clientY-b.top)/b.height]
    .map((x,j)=>clamp(Math.floor(x*r[j+2]+r[j]),0,511));
  annotations.push({series:k+1,frame:native()-4*k,xy});refresh();
 };
}
$('undo').onclick=()=>{annotations.pop();refresh()};
$('save').onclick=()=>{
 const record={source:'rca_joint',frame_base:0,shape:[512,512],origin:'top-left',
    kind:'unverified_contour_samples',points:annotations};
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(record,null,2)],{type:'application/json'}));
 a.download='heart_edge_points.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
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
 surface.setAttribute('weight',new T.BufferAttribute(floats(D.outline.weight),1));
 surface.setIndex(new T.BufferAttribute(new Uint32Array(bytes(D.heart.faces).buffer),1));
 const material=new T.ShaderMaterial({
  transparent:true,depthWrite:false,side:T.FrontSide,
  uniforms:{enabled:{value:1}},
  vertexShader:'attribute float weight;varying float w;varying vec3 N,V;void main(){vec4 p=modelViewMatrix*vec4(position,1.);N=normalMatrix*normal;V=-p.xyz;w=weight;gl_Position=projectionMatrix*p;}',
  fragmentShader:'uniform float enabled;varying float w;varying vec3 N,V;void main(){vec3 n=normalize(N);float r=pow(1.-abs(dot(n,normalize(V))),2.);float l=max(0.,dot(n,normalize(vec3(-.5,.8,.6))));float m=enabled*w;vec3 col=mix(vec3(.31,.54,.72),vec3(.18,.91,.80),m)+l*.14+r*.12;gl_FragColor=vec4(col,.09+.26*r+.07*l+.24*m);}'
 });
 const heart=new T.Mesh(surface,material);heart.renderOrder=-1;scene.add(heart);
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
   specular:0xffdfcc,shininess:48,transparent:true,opacity,side:T.DoubleSide,depthWrite:false});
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
 const tip=new T.Mesh(new T.SphereGeometry(.44,16,12),new T.MeshBasicMaterial({color:0x9cffee,transparent:true}));
 scene.add(tip);tip.renderOrder=4;
 let current;
 function paint(){
  renderer.render(scene,cam);
  for(const name of ['A','B']){
   const el=$(name.toLowerCase()),branch=current?.branches[name];
   if(!branch){el.hidden=true;continue}
   const p=vec(branch.path.at(-1)).project(cam);
   el.hidden=Math.abs(p.x)>.91||Math.abs(p.y)>.92||Math.abs(p.z)>1;
   el.style.left=(p.x+1)*host.clientWidth/2+4+'px';el.style.top=(1-p.y)*host.clientHeight/2-15+'px';
  }
 }
 render3D=()=>{
  current=full?null:pose(t);
  const motion=$('drive').checked,lo=Math.floor(t),u=t-lo,w=ease(u);
  const a=D.arc[lo],b=D.arc[Math.ceil(t)],axis=D.cameras[0].u_lps;
  heart.visible=$('mesh').checked;material.uniforms.enabled.value=motion?1:0;
  for(let i=0;i<a.delta.length;i++){
   const d=motion?mix(a.delta[i],b.delta[i],w)+u*(1-u)*((1-u)*a.tangent[i]-u*b.tangent[i]):0;
   for(let j=0;j<3;j++)pos.array[3*i+j]=meshBase[3*i+j]+d*axis[j];
  }
  pos.needsUpdate=true;surface.computeVertexNormals();
  tip.visible=!full;
  if(full){trunk(null);wire(null);sides.A(null);sides.B(null);paint();return}
  trunk(current.path,D.radii);
  for(const name in sides)sides[name](current.branches[name]?.path,.68);
  const guide=route(current,fraction);
  wire(fraction>0?guide.points:null,.29);tip.position.fromArray(guide.tip);paint();
 };
 function preset(close){
  const c=D.cameras[0];
  cam.up.copy(vec(c.v_lps)).negate();
  controls.target.copy(close?new T.Vector3(-10,160,-719):new T.Vector3(10,129,-720));
  const offset=vec(c.n_lps).negate().addScaledVector(vec(c.u_lps),close?.36:0).normalize();
  cam.position.copy(controls.target).addScaledVector(offset,(close?211:335)/Math.min(1,cam.aspect));
  controls.update();paint();
 }
 function size(){
  const w=host.clientWidth,h=host.clientHeight;
  renderer.setSize(w,h,false);cam.aspect=w/h;cam.updateProjectionMatrix();paint();
 }
 controls.addEventListener('change',paint);
 $('focus').onclick=()=>preset(true);$('reset').onclick=()=>preset(false);
 new ResizeObserver(size).observe(host);size();preset(false);
 $('loading').hidden=true;refresh();requestAnimationFrame(animate);
}
refresh();
build().catch(error=>{$('loading').textContent='三维显示失败，请检查 WebGL 2';console.error(error)});
