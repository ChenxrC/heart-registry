'use strict';
const D=window.SIDE,$=id=>document.getElementById(id);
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

const faces=new Uint32Array(bytes(D.faces).buffer);
for(let i=0;i<faces.length;i+=3)[faces[i],faces[i+1]]=[faces[i+1],faces[i]];
for(const f of D.frames){
 f.v=new Float32Array(bytes(f.vertices).buffer);
 $('frames').add(new Option('S1 '+f.s1+'  /  S2 '+f.s2,f.s1));
}
$('frames').value='22';
const inside='#ff906b',outside='#52e2c1',focus='#ffe493';
const color=x=>x<0?inside:outside;
const selected=()=>D.frames[+$('frames').value-18];
const line=()=>selected().paths[$('route').value];
const index=()=>+$('position').value;
let xray=true,render=()=>{},rebuild=()=>{};
function slice(){
 const c=$('slice').getContext('2d'),v=selected().v;
 const [px,py,pz]=line().path[index()];
 const z=pz+1e-7; // Keep a plane through a sample from coinciding with a mesh vertex.
 const next=new Map(),coords=new Map();
 for(let j=0;j<faces.length;j+=3){
  const edges=[];
  for(let k=0;k<3;k++){
   let a=faces[j+k],b=faces[j+(k+1)%3];
   if((v[a*3+2]<z)===(v[b*3+2]<z))continue;
   if(a>b)[a,b]=[b,a];
   const key=a*v.length+b;
   const t=(z-v[a*3+2])/(v[b*3+2]-v[a*3+2]);
   const xy=[0,1].map(d=>v[a*3+d]+t*(v[b*3+d]-v[a*3+d]));
   coords.set(key,xy);edges.push(key);
  }
  if(!edges.length)continue;
  if(edges.length!==2)throw Error('Unexpected plane intersection');
  for(const [a,b] of [edges,edges.slice().reverse()]){
   if(!next.has(a))next.set(a,[]);next.get(a).push(b);
  }
 }
 const transform=([x,y])=>[480+(x-10)*5.05,372+(y-132)*5.05];
 c.clearRect(0,0,960,744);
 c.lineWidth=1;c.strokeStyle='#173047';
 for(let i=-9;i<=9;i++){
  c.beginPath();c.moveTo(480+50.5*i,0);c.lineTo(480+50.5*i,744);
  c.moveTo(0,372+50.5*i);c.lineTo(960,372+50.5*i);c.stroke();
 }
 c.beginPath();
 const visited=new Set();
 for(const start of next.keys()){
  if(visited.has(start))continue;
  c.moveTo(...transform(coords.get(start)));
  let prev=-1,cur=start;
  do{
   visited.add(cur);
   const chain=next.get(cur);
   if(chain.length!==2)throw Error('Non-closed section');
   const to=chain[0]===prev?chain[1]:chain[0];
   prev=cur;cur=to;c.lineTo(...transform(coords.get(cur)));
  }while(cur!==start&&!visited.has(cur));
  if(cur!==start)throw Error('Section traversal error');
  c.closePath();
 }
 c.fillStyle='#234966';c.fill('evenodd');c.strokeStyle='#91bad7';c.lineWidth=3;c.stroke();
 const [x,y]=transform([px,py]),d=line().distance[index()];
 c.lineWidth=2;c.setLineDash([6,7]);c.strokeStyle='#c4dbed77';c.beginPath();
 c.moveTo(0,y);c.lineTo(960,y);c.moveTo(x,0);c.lineTo(x,744);c.stroke();c.setLineDash([]);
 c.beginPath();c.arc(x,y,9,0,Math.PI*2);c.fillStyle=color(d);c.fill();
 c.beginPath();c.arc(x,y,16,0,Math.PI*2);c.strokeStyle=focus;c.lineWidth=3;c.stroke();
 c.strokeStyle='#bdd4e7';c.lineWidth=4;c.beginPath();c.moveTo(45,695);c.lineTo(146,695);c.stroke();
 c.fillStyle='#b6cfe6';c.font='24px system-ui';c.fillText('20 mm',51,681);
 c.fillStyle=color(d);c.font='bold 29px "Microsoft YaHei"';c.fillText(d<0?'网格内':'网格外',38,52);
 $('level').textContent='LPS　Z = '+pz.toFixed(1)+' mm';
}
function plot(){
 const canvas=$('curve'),width=canvas.clientWidth,height=canvas.clientHeight;
 canvas.width=width*2;canvas.height=height*2;
 const c=canvas.getContext('2d');c.scale(2,2);
 const a=line().arc,d=line().distance,s=line().stats;
 const X=x=>55+(width-86)*x/s.length_mm,Y=y=>height*.5-y*(height-24)/40;
 c.font='12px system-ui';c.textAlign='right';
 for(let v=-20;v<=20;v+=10){
  c.fillStyle=v===0?'#d8e5f4':'#94aac0';c.fillText((v>0?'+':'')+v,42,Y(v)+4);
  c.beginPath();c.moveTo(55,Y(v));c.lineTo(width-31,Y(v));c.strokeStyle=v===0?'#7291a9':'#263e53';c.stroke();
 }
 for(const hit of s.crossings_mm){
  c.beginPath();c.setLineDash([4,5]);c.moveTo(X(hit),7);c.lineTo(X(hit),height-7);
  c.strokeStyle='#718398';c.stroke();c.setLineDash([]);
 }
 for(let i=1;i<d.length;i++){
  c.beginPath();c.moveTo(X(a[i-1]),Y(d[i-1]));c.lineTo(X(a[i]),Y(d[i]));
  c.strokeStyle=color(d[i]);c.lineWidth=2.5;c.lineCap='round';c.stroke();
 }
 const i=index(),x=X(a[i]),y=Y(d[i]);c.strokeStyle=focus;c.lineWidth=1.5;
 c.beginPath();c.moveTo(x,4);c.lineTo(x,height-4);c.stroke();
 c.beginPath();c.arc(x,y,5,0,Math.PI*2);c.fillStyle=focus;c.fill();
}
function update(){
 const {arc,distance,stats,count}=line(),i=index(),d=distance[i];
 $('value').textContent=(d<0?'内 ':'外 ')+Math.abs(d).toFixed(2)+' mm';
 $('value').style.color=color(d);
 $('distance').textContent='距路径起点 '+arc[i].toFixed(1)+' / '+stats.length_mm.toFixed(1)+' mm　·　采样 '+(i+1)+' / '+distance.length;
 $('ring').textContent='当前显示管周有 '+count[i]+' / '+stats.ring_samples+' 点在网格内';
 slice();plot();render();
}
function extreme(min){
 const d=line().distance;
 $('position').value=d.indexOf(min?Math.min(...d):Math.max(...d));update();
}
function change(){
 const paths=selected().paths;
 if(!paths[$('route').value])$('route').value='RCA';
 for(const opt of $('route').options)opt.disabled=!paths[opt.value];
 const s=line().stats;
 $('position').max=s.n-1;$('fraction').textContent=(100*s.inside_fraction).toFixed(1)+'%';
 $('cross').textContent=s.crossings_mm.length;
 $('deep').disabled=s.min_mm>=0;$('far').disabled=s.max_mm<=0;
 rebuild();extreme(s.min_mm<0);
}
function style(transparent){
 xray=transparent;$('see').classList.toggle('on',xray);$('solid').classList.toggle('on',!xray);
 $('desc').textContent=xray?'透视显示完整路径，按中心线内外着色。拖动旋转，滚轮缩放。':'按深度绘制。网格内或被前方表面挡住的血管均会隐藏。';
 render();
}
$('frames').onchange=$('route').onchange=change;$('position').oninput=update;
$('deep').onclick=()=>extreme(true);$('far').onclick=()=>extreme(false);
$('solid').onclick=()=>style(false);$('see').onclick=()=>style(true);
function pick(e){
 const b=$('curve').getBoundingClientRect(),l=line();
 const s=(e.clientX-b.left-55)/(b.width-86)*l.stats.length_mm;
 let i=l.arc.findIndex(x=>x>=s);
 if(i<0)i=l.arc.length-1;
 if(i>0&&Math.abs(l.arc[i-1]-s)<Math.abs(l.arc[i]-s))i--;
 $('position').value=i;update();
}
$('curve').onpointerdown=e=>{$('curve').setPointerCapture(e.pointerId);pick(e)};
$('curve').onpointermove=e=>{if(e.buttons===1)pick(e)};
window.addEventListener('resize',plot);
async function start(){
 const [T,Orbit]=await libraries(),scene=new T.Scene(),host=$('scene');
 const renderer=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true});
 renderer.setPixelRatio(Math.min(2,devicePixelRatio));host.append(renderer.domElement);
 const camera=new T.PerspectiveCamera(31,1,.1,1800);camera.up.set(0,0,1);
 const controls=new Orbit(camera,renderer.domElement);controls.minDistance=50;controls.maxDistance=1000;
 const mesh=new T.BufferGeometry();
 mesh.setIndex(new T.BufferAttribute(faces,1));
 const heart=new T.Mesh(mesh,new T.MeshPhongMaterial({color:0x5081a6,shininess:26,transparent:true}));
 scene.add(heart);
 const light=new T.DirectionalLight(0xf1fcff,2.3);light.position.set(2,-3,6);
 scene.add(light,new T.HemisphereLight(0xffffff,0x93afcc,1.7));
 const marker=new T.Mesh(new T.SphereGeometry(2.6,24,15),new T.MeshBasicMaterial({color:0xffe692,transparent:true}));
 const vessel=new T.Mesh(new T.BufferGeometry(),new T.MeshPhongMaterial({vertexColors:true,transparent:true,shininess:20}));
 vessel.renderOrder=1;marker.renderOrder=2;scene.add(marker,vessel);
 const paint=()=>renderer.render(scene,camera);
 rebuild=()=>{
  mesh.setAttribute('position',new T.BufferAttribute(selected().v,3));mesh.computeVertexNormals();mesh.computeBoundingSphere();
  const p=line(),n=p.stats.ring_samples,pts=p.path.map(q=>new T.Vector3(...q));
  const pos=[],colors=[],tri=[];
  const normal=new T.Vector3(),last=new T.Vector3(),q=new T.Quaternion();
  for(let i=0;i<pts.length;i++){
   const dir=pts[Math.min(i+1,pts.length-1)].clone().sub(pts[Math.max(0,i-1)]).normalize();
   if(i===0)normal.crossVectors(dir,Math.abs(dir.z)<.99?new T.Vector3(0,0,1):new T.Vector3(1,0,0)).normalize();
   else normal.applyQuaternion(q.setFromUnitVectors(last,dir)).normalize();
   const bin=dir.clone().cross(normal).normalize();last.copy(dir);
   for(let j=0;j<n;j++){
    const angle=j*2*Math.PI/n,r=p.radii[i];
    pos.push(...pts[i].clone().addScaledVector(normal,r*Math.cos(angle)).addScaledVector(bin,r*Math.sin(angle)).toArray());
    colors.push(...new T.Color(color(p.distance[i])).toArray());
    if(i<pts.length-1){
     const a=i*n+j,b=i*n+(j+1)%n;
     tri.push(a,b,a+n,b,b+n,a+n);
    }
   }
  }
  vessel.geometry.dispose();const geo=new T.BufferGeometry();
  geo.setAttribute('position',new T.Float32BufferAttribute(pos,3));
  geo.setAttribute('color',new T.Float32BufferAttribute(colors,3));
  geo.setIndex(tri);geo.computeVertexNormals();vessel.geometry=geo;
 };
 render=()=>{
  marker.position.fromArray(line().path[index()]);
  heart.material.opacity=xray?.31:1;heart.material.depthWrite=!xray;paint();
 };
 function size(){
  const w=host.clientWidth,h=host.clientHeight;
  renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();paint();
 }
 function reset(){
  controls.target.set(10,129,-729);camera.position.copy(controls.target)
    .addScaledVector(new T.Vector3(.46,-1,.2).normalize(),335/Math.min(1,camera.aspect));
  controls.update();paint();
 }
 controls.addEventListener('change',paint);$('reset').onclick=reset;
 new ResizeObserver(size).observe(host);change();size();reset();style(true);
 $('loading').hidden=true;
}
change();start().catch(error=>{$('loading').textContent='三维显示需 WebGL 2，仍可查看切面';console.error(error)});
