'use strict';
const D=window.ATTACHMENT,$=id=>document.getElementById(id);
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
for(const frame of D.motion){
 frame.vertices=floats(frame.vertices);
 frame.tangent=floats(frame.tangent);
}
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x)),mix=(a,b,u)=>a+(b-a)*u;
const ease=u=>u*u*(3-2*u),blend=(a,b,u)=>a.map((x,i)=>mix(x,b[i],u));
let t=22,dir=1,playing=false,auto=false,wireDir=1,fraction=.56;
let mode='fit',tick=true,last=0,render3D=()=>{};

const selected=()=>$('route').value;
const limits=()=>selected()==='A'?[22,23]:selected()==='B'?[20,22]:[18,24];
const native=()=>Math.round(t);
const showVessels=()=>$('vessels').checked;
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
const images=D.shots.map(group=>group.map(image));
function drawView(id,k,raw){
 const c=$(id).getContext('2d'),i=native()-18,fr=D.frames[native()];
 c.save();const z=lens?3:1;
 if(lens){
  const [x,y]=lens.xy[k];
  c.translate(256-z*clamp(x,256/z,512-256/z),256-z*clamp(y,256/z,512-256/z));c.scale(z,z);
 }
 c.drawImage(raw,0,0);
 function line(pts,color,width,close=false,dash=[]){
  c.beginPath();c.strokeStyle=color;c.lineWidth=width/z;c.setLineDash(dash.map(q=>q/z));
  pts.forEach(([x,y],j)=>j?c.lineTo(x,y):c.moveTo(x,y));
  if(close)c.closePath();c.stroke();c.setLineDash([]);
 }
 function dot([x,y],r,color){
  c.beginPath();c.arc(x,y,r/z,0,2*Math.PI);c.fillStyle=color;c.fill();
  c.lineWidth=1/z;c.strokeStyle='#213153';c.stroke();
 }
 if($('outline').checked){
  line(fr.outline[k],'#65edee',2.1,true);
  if(k===0)for(const p of D.edge[i])dot(p,2.8,'#ffe288');
 }
 if($('project').checked&&showVessels()){
  if(mode!=='previous'&&$('reference').checked){
   const rawFrame=D.runs.previous.frames[native()];
   for(const obj of [rawFrame,...Object.values(rawFrame.branches)])line(obj.projection[k],'#ffe187',2.7,false,[6,5]);
  }
  line(fr.projection[k],'#fa675e',3.2);
  for(const [name,b] of Object.entries(fr.branches)){
   const points=b.projection[k];line(points,'#ffadd6',3);dot(points[0],4,'#ffc6d9');
   c.font='bold '+(16/z)+'px system-ui';c.fillStyle='#ffe3ea';c.fillText(name,points[0][0]-13,points[0][1]-8);
  }
  const wire=route(fr,fraction).points.map(p=>project(p.map((x,j)=>x-fr.offset[j]),D.cameras[k]));
  line(wire,'#fff1ab',1.6);dot(wire.at(-1),4.2,'#89fff9');
 }
 if($('marks').checked){
  for(const m of D.marks.filter(m=>m.s1===native())){
   const [x,y]=m.xy[k],s=10/z;
   line([[x,y],m.direction_xy[k]],'#66f9e1',2,false,[4,3]);
   if($('project').checked&&showVessels())dot(fr.branches[m.branch].projection[k][0],5.3,'#ff79a2');
   for(const [color,width] of [['#01252c',4.8],['#66f9e1',2.4]]){
    line([[x-s,y],[x+s,y]],color,width);line([[x,y-s],[x,y+s]],color,width);
   }
  }
 }
 c.restore();
}
let lens=null;
const labels={raw:'原始配准',previous:'上版附着',fit:'人工约束后'};
const desc={
 raw:'原始三维位置存在穿入。可开启“透视血管”查看遮挡部分。',
 previous:'上版已约束管壁间距。切到人工约束后，可比较同一帧同一视角的偏差。',
 fit:'点击表格中的分叉可检查局部。留出复测为移除该组人工标记后重新拟合的偏差。'
};
const fmt=values=>values.map(v=>v.toFixed(2)).join(' / ');
for(const [id,m] of D.marks.entries()){
 const row=$('reviewRows').insertRow(),btn=document.createElement('button');
 row.id='mark-'+id;
 btn.id='jump-'+id;btn.textContent=m.branch+'　'+m.s1+' / '+m.s2;
 row.insertCell().append(btn);
 for(const values of [m.before.error_px,m.after.error_px,m.withheld_error_px])row.insertCell().textContent=fmt(values);
 btn.onclick=()=>{
  stop();$('route').value='';$('time').min=18;$('time').max=24;
  $('vessels').checked=true;$('marks').checked=true;$('project').checked=true;
  t=m.s1;lens=m;refresh();
 };
}
$('whole').onclick=()=>{lens=null;refresh()};
function describe(){
 D.marks.forEach((m,i)=>$('mark-'+i).classList.toggle('active',m===lens));
 $('whole').disabled=!lens;
 if(!lens)return desc[mode];
 const m=lens,b=D.frames[m.s1].branches[m.branch];
 const errors=m.xy.map(([x,y],i)=>Math.hypot(b.projection[i][0][0]-x,b.projection[i][0][1]-y));
 return m.branch+'　'+labels[mode]+'根部偏差 '+fmt(errors)+' px。'+
  (m.direction_role==='upstream'?'短线标记主干来向。':m.branch==='B'?'双视角点仍有冲突。':'短线表示侧支方向提示。');
}
for(const [key,label] of Object.entries(labels)){
 const row=$('numbers').insertRow(),v=D.runs[key].total;
 row.id='row-'+key;
 for(const x of [label,(100*v.fraction).toFixed(1)+'%',...v.mean.map(q=>q.toFixed(2))])row.insertCell().textContent=x;
}
function refresh(){
 if(lens&&(playing||native()!==lens.s1))lens=null;
 const i=native()-18,frame=D.frames[native()];
 $('time').value=t;$('depth').value=fraction*1000;
 $('readout').textContent='S1  '+t.toFixed(2);
 $('play').textContent=playing?'暂停':'播放';$('wire').textContent=auto?'停止进退':'自动进退';
 $('percent').textContent=(fraction*100).toFixed(1)+'%';
 $('wireRow').hidden=!showVessels();$('wireKey').hidden=!showVessels();
 $('wireKey').innerHTML=$('color').checked?'<span class="green">● 壳外</span>　● 壳内　<i>● 模拟导丝</i>':'● 主干　<span style="color:#ff98bd">● 侧支</span>　<i>● 模拟导丝</i>';
 $('model').textContent=labels[mode]+' · 右冠';
 $('inside').textContent=(frame.inside*100).toFixed(1)+'%';
 $('closest').textContent='最小有符号距离  '+Math.min(...frame.distance).toFixed(2)+' mm';
 $('occ').textContent=$('xray').checked?'透视显示':'按深度遮挡';
 $('detail').textContent=describe();
 $('f0').textContent='S1　'+native();
 $('f1').textContent='S2　'+(native()-4);
 const errors=selected()?frame.branches[selected()].mean:frame.mean;
 $('residual').textContent=(selected()?'侧支 '+selected():'主干')+'回投均距　'+errors.map(v=>v.toFixed(2)).join(' / ')+' px';
 $('warning').textContent=frame.review?'S2 待复核':Math.max(...errors)>6?'偏差较大':'';
 $('reference').disabled=mode==='previous';
 drawView('v0',0,images[0][i]);drawView('v1',1,images[1][i]);
 render3D();
}
function setRoute(name){
 $('route').value=name;
 const [lo,hi]=limits();$('time').min=lo;$('time').max=hi;t=clamp(t,lo,hi);
 dir=t===hi?-1:1;refresh();
}
function setMode(name){
 mode=name; D.frames=D.runs[mode].frames;D.cameras=D.runs[mode].cameras;
 for(const k of Object.keys(labels))$('row-'+k).classList.toggle('on',k===mode);
 for(const button of document.querySelectorAll('[data-mode]')){
  const ok=button.dataset.mode===mode;
  button.classList.toggle('on',ok);button.setAttribute('aria-pressed',String(ok));
 }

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
for(const id of ['project','outline','net','xray','color','reference','marks'])$(id).onchange=refresh;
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
 // This CT export has inward winding. Only reverse the display index buffer.
 const index=new Uint32Array(bytes(D.heart.faces).buffer);
 for(let i=0;i<index.length;i+=3){
  const j=index[i];index[i]=index[i+1];index[i+1]=j;
 }
 surface.setIndex(new T.BufferAttribute(index,1));
 const material=new T.ShaderMaterial({
  transparent:false,depthWrite:true,side:T.FrontSide,
  vertexShader:'varying vec3 N,V;void main(){vec4 p=modelViewMatrix*vec4(position,1.);N=normalMatrix*normal;V=-p.xyz;gl_Position=projectionMatrix*p;}',
  fragmentShader:`
  varying vec3 N,V;
  void main(){
    vec3 n=normalize(N);
    float r=pow(1.-abs(dot(n,normalize(V))),1.7);
    float l=max(0.,dot(n,normalize(vec3(-.45,.8,.55))));
    vec3 color=vec3(.78,.38,.41);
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
  const colors=new T.BufferAttribute(new Float32Array(count*sides*3),3);
  const tone=new T.Color();g.setAttribute('color',colors);
  const mat=new T.MeshPhongMaterial({color,emissive:order===3?0xe09318:0x030709,
   specular:0xffdfcc,shininess:48,vertexColors:true,transparent:true,opacity,side:T.DoubleSide,depthWrite:false,depthTest:false});
  const object=new T.Mesh(g,mat);scene.add(object);object.renderOrder=order;object.frustumCulled=false;
  const q=new T.Quaternion(),last=new T.Vector3(),normal=new T.Vector3(),bin=new T.Vector3();
  const axis=new T.Vector3(),vertex=new T.Vector3(),z=new T.Vector3(0,0,1);
  return (points,radius,distance)=>{
   object.visible=!!points;
   if(!points)return;
   if(points.length>count)throw Error('Tube capacity exceeded');
   mat.depthTest=!$('xray').checked;
   const pts=points.map(vec);
   for(let i=0;i<pts.length;i++){
    axis.subVectors(pts[Math.min(pts.length-1,i+1)],pts[Math.max(i-1,0)]).normalize();
    if(i===0)normal.crossVectors(axis,Math.abs(axis.z)<.99?z:new T.Vector3(1,0,0)).normalize();
    else normal.applyQuaternion(q.setFromUnitVectors(last,axis)).normalize();
    bin.crossVectors(axis,normal).normalize();last.copy(axis);
    const r=Array.isArray(radius)?radius[i]:radius;
    tone.setHex(!distance?0xffffff:$('color').checked?(distance[i]<0?0xe51f16:0x16c5aa):(order===1?0xf64a39:0xf5679d));
    for(let j=0;j<sides;j++){
     const a=2*Math.PI*j/sides;
     vertex.copy(pts[i]).addScaledVector(normal,r*Math.cos(a)).addScaledVector(bin,r*Math.sin(a));
     p.setXYZ(i*sides+j,vertex.x,vertex.y,vertex.z);
     colors.setXYZ(i*sides+j,tone.r,tone.g,tone.b);
    }
   }
   // Duplicate unused tail rings so the normals at a retreating wire tip stay local.
   const tail=(pts.length-1)*sides*3;
   for(let i=pts.length;i<count;i++)p.array.copyWithin(i*sides*3,tail,tail+sides*3);
   colors.needsUpdate=true;p.needsUpdate=true;g.setDrawRange(0,6*(pts.length-1)*sides);g.computeVertexNormals();
  };
 }
 const trunk=tube(501,20,0xffffff,.72,1),wire=tube(582,10,0xffdb62,1,3);
 const sides={A:tube(81,14,0xffffff,.78,2),B:tube(81,14,0xffffff,.78,2)};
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
  const a=D.motion[lo-18],b=D.motion[Math.ceil(t)-18];
  net.visible=$('net').checked;
  for(let j=0;j<pos.array.length;j++){
   pos.array[j]=mix(a.vertices[j],b.vertices[j],w)+u*(1-u)*((1-u)*a.tangent[j]-u*b.tangent[j]);
  }
  pos.needsUpdate=true;surface.computeVertexNormals();
  tip.visible=!!current;
  if(!current){trunk(null);wire(null);sides.A(null);sides.B(null);paint();return}
  const fr=D.frames[native()];
  tip.material.depthTest=!$('xray').checked;
  trunk(current.path,D.radii,fr.distance);
  for(const name in sides)sides[name](current.branches[name]?.path,.68,fr.branches[name]?.distance);
  const guide=route(current,fraction);
  wire(fraction>0?guide.points:null,.29);tip.position.fromArray(guide.tip);paint();
 };
 function preset(close,front=false){
  const c=D.cameras[0];
  cam.up.set(0,0,1);
  controls.target.copy(close?new T.Vector3(-20,149,-729):new T.Vector3(10,129,-729));
  const axis=front?new T.Vector3(.0715,-.9959,.0557):
   close?new T.Vector3(-1,.93,-.4):
   new T.Vector3(-1,.89,-.30);
  cam.position.copy(controls.target).addScaledVector(axis.normalize(),(close?235:346)/Math.min(1,cam.aspect));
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
 $('loading').hidden=true;setMode('fit');requestAnimationFrame(animate);
}
setMode('fit');
build().catch(error=>{$('loading').textContent='三维显示失败，请检查 WebGL 2';console.error(error)});
