'use strict';
// Orthographic CAD views of the model. The detector view uses the native
// pinhole projection instead. The canvas path works offline without a GPU.
window.CameraScene = function(canvas, state, choose, overlay) {
  const c=canvas.getContext('2d'), colors=state.colors, PI=Math.PI;
  const add=(a,b)=>a.map((x,i)=>x+b[i]), sub=(a,b)=>a.map((x,i)=>x-b[i]);
  const mul=(a,s)=>a.map(x=>x*s), dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0);
  const unit=a=>mul(a,1/Math.hypot(...a)), clamp=(x,min,max)=>Math.max(min,Math.min(max,x));
  const zero=[0,0,0], white='#eaf4fc', pale='#8caac0', dark='#081928';
  const around=(p,a,u,b,v)=>add(p,add(mul(a,u),mul(b,v)));
  let yaw,elevation,right,up,eye,center,zoom,scale,W,H,origin,pan;
  let hits=[],frame=0,drag=null,pinch=null;
  const fingers=new Map();
  function line(points,stroke,lw=1,dash=[]) {
    c.beginPath();points.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));
    c.strokeStyle=stroke;c.lineWidth=lw;c.setLineDash(dash);c.stroke();c.setLineDash([]);
  }
  function poly(points,fill,stroke,lw=1) {
    c.beginPath();points.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.closePath();
    c.fillStyle=fill;c.fill();if(stroke){c.lineWidth=lw;c.strokeStyle=stroke;c.stroke()}
  }
  function disk([x,y],r,color,border,lw=1) {
    c.beginPath();c.arc(x,y,r,0,PI*2);c.fillStyle=color;c.fill();
    if(border){c.strokeStyle=border;c.lineWidth=lw;c.stroke()}
  }
  function text(s,x,y,color,align='center',size=12) {
    c.font='500 '+size+'px "Segoe UI","Microsoft YaHei",sans-serif';
    c.textBaseline='middle';c.textAlign=align;c.fillStyle=color;c.fillText(s,x,y);
  }
  function project(xyz) {
    const d=sub(xyz,center);
    return [origin[0]+scale*dot(d,right),origin[1]-scale*dot(d,up)];
  }
  const path=(pts,...args)=>line(pts.map(project),...args);
  const depth=p=>dot(sub(p,center),eye);
  function tag(s,at,color,dx,dy,index=null){
    c.font='500 12px "Segoe UI","Microsoft YaHei",sans-serif';
    const w=c.measureText(s).width+19,h=24;
    let x=clamp(at[0]+dx,5+w/2,W-5-w/2),y=clamp(at[1]+dy,15,H-15);
    if(at[0]<-16||at[0]>W+16||at[1]<-16||at[1]>H+16)return;
    if(Math.hypot(dx,dy)>23)line([at,[x,y]],color+'90',1);
    c.beginPath();c.roundRect(x-w/2,y-h/2,w,h,5);
    c.fillStyle='#0a1927f5';c.fill();c.strokeStyle=color+(index===state.selected?'cf':'64');c.lineWidth=1;c.stroke();
    text(s,x,y+.5,color);
    if(index!==null)hits.push({x,y,w:w+6,h:h+8,index});
  }
  function glow(p,color,r=4) {
    c.save();c.shadowBlur=13;c.shadowColor=color;disk(p,r,color,dark,1.3);c.restore();
  }
  function grid() {
    const z=state.mode==='close'?center[2]-13:-365;
    const step=state.mode==='close'?5:100, extent=step*10;
    const o=state.mode==='close'?[center[0],center[1],z]:[0,0,z];
    if(Math.abs(eye[2])<.04)return;
    for(let i=-10;i<=10;i++) {
      const color=i===0?'#81a8c035':i%5===0?'#81a8c021':'#81a8c014';
      path([add(o,[step*i,-extent,0]),add(o,[step*i,extent,0])],color);
      path([add(o,[-extent,step*i,0]),add(o,[extent,step*i,0])],color);
    }
  }
  function compass() {
    const o=[45,H-45],names=[];
    for(let j=0;j<3;j++){
      const d=[right[j],-up[j]],color=['#f19589','#80dcba','#88bcff'][j];
      if(Math.hypot(...d)<.15)continue;
      line([o,add(o,mul(d,25))],color,1.7);disk(add(o,mul(d,25)),2.1,color);
      const pos=add(o,mul(unit(d),34));
      for(const previous of names)if(Math.hypot(...sub(previous,pos))<14)pos[0]+=pos[0]>=previous[0]?14:-14;
      names.push(pos);text('XYZ'[j],...pos,color,'center',11);
    }
    disk(o,2.3,white);
    const best=[.1,.2,.5,1,2,5,10,20,50,100,200,500,1000,2000].filter(v=>v*scale<=Math.min(W*.18,100)).pop();
    if(!best)return;
    const x=W-72-best*scale,y=H-23;
    line([[x,y-4],[x,y],[W-72,y],[W-72,y-4]],pale,1.5);
    text(best+' mm',(x+W-72)/2,y-13,pale,'center',11);
  }
  function fit() {
    eye=[Math.cos(elevation)*Math.sin(yaw),-Math.cos(elevation)*Math.cos(yaw),Math.sin(elevation)];
    right=[Math.cos(yaw),Math.sin(yaw),0];
    up=[-Math.sin(yaw)*Math.sin(elevation),Math.cos(yaw)*Math.sin(elevation),Math.cos(elevation)];
    center=state.mode==='close'?state.model.points[state.point].xyz:[-35,180,-65];
    if(state.mode==='close')scale=Math.min(W/55,H/44)*zoom;
    else if(state.mode==='beam')scale=Math.min((W-48)/512,(H-118)/512)*zoom;
    else if(state.mode==='top')scale=Math.min((W-88)/1160,(H-140)/1210)*zoom;
    else scale=Math.min((W-(W<550?112:184))/1220,(H-122)/936)*zoom;
    origin=add([W*.5,H*.51],pan);
  }
  function frustum(v,index) {
    const source=project(v.source),color=colors[index],corners=v.corners.map(project);
    const on=index===state.selected;
    for(let i=0;i<4;i++) {
      const corner=corners[i], next=corners[(i+1)%4];
      poly([source,corner,next],color+(on?'0c':'06'));
      line([source,corner],color+(on?'82':'50'),.85);
    }
    line([source,project(v.center)],color+'7a',1,[2,6]);
  }
  function detector(v,i) {
    const base=v.corners.map(project), color=colors[i], active=i===state.selected;
    const behind=v.corners.map(p=>project(add(p,mul(v.n,10))));
    const shadow=project(v.center);
    if(active) {
      c.save();c.shadowBlur=18;c.shadowColor=color+'66';poly(base,'#213c50');c.restore();
    }
    for(let k=0;k<4;k++){
      const l=(k+1)%4;
      poly([base[k],base[l],behind[l],behind[k]],'#233f50','#587286',.6);
    }
    poly(base,'#132231');
    if(state.surface) {
      const [a,b,,d]=base,u=mul(sub(b,a),1/512),w=mul(sub(d,a),1/512);
      c.save();c.transform(...u,...w,...a);
      c.drawImage(state.pictures[v.key],62,62,388,388);c.restore();
    }
    line([...base,base[0]],color,active?2:1.25);
    for(const p of base)disk(p,1.75,color);
    if(i!==1||state.third)disk(project(state.model.points[state.point].impacts[i]),2.4,color,dark);
    hits.push({x:shadow[0],y:shadow[1],w:Math.max(25,100*scale),h:Math.max(25,108*scale),index:i});
  }
  // Decorative tube housing lies behind the source; optics always start at v.source.
  function housing(v,i) {
    const col=colors[i], segments=24;
    const ring=(s,r)=>Array.from({length:segments},(_,j)=>{
      const a=2*PI*j/segments;
      return around(add(v.source,mul(v.n,-s)),v.u,r*Math.cos(a),v.v,r*Math.sin(a));
    });
    const faces=[];
    const addFace=(pts,color)=>faces.push([pts.reduce((s,p)=>s+depth(p),0)/pts.length,pts,color]);
    const stack=[[0,13],[12,22],[16,28],[28,28],[31,33],[74,33],[82,25]].map(([s,r])=>ring(s,r));
    addFace(stack[0],col);addFace(stack.at(-1),'#688499');
    for(let j=0;j<stack.length-1;j++){
      for(let k=0;k<segments;k++){
        const l=(k+1)%segments, a=stack[j], b=stack[j+1];
        const normal=unit(sub(a[k],add(v.source,mul(v.n,dot(sub(a[k],v.source),v.n)))));
        const lit=Math.max(0,dot(normal,[-.43,-.39,.81]));
        const level=22+42*lit+(j===0?10:0);
        addFace([a[k],a[l],b[l],b[k]],j===2?col:'hsl(205,23%,'+level+'%)');
      }
    }
    faces.sort((a,b)=>a[0]-b[0]);
    for(const [,pts,col] of faces)poly(pts.map(project),col,col,.65);
    glow(project(v.source),col,4);
    const p=project(add(v.source,mul(v.n,-44)));
    hits.push({x:p[0],y:p[1],w:Math.max(30,78*scale),h:Math.max(30,78*scale),index:i});
  }
  function overview(){
    const {views,points}=state.model, point=points[state.point];
    grid();
    if(state.cone)views.forEach(frustum);
    const draw=[];
    views.forEach((v,i)=>{
      draw.push([depth(v.center),()=>detector(v,i)],[depth(v.source),()=>housing(v,i)]);
    });
    draw.sort((a,b)=>a[0]-b[0]).forEach(([,fn])=>fn());
    views.forEach((v,i)=>{
      if(v.role==='target'&&!state.third)return;
      const p=[v.source,point.impacts[i]], dash=v.role==='target'?[8,5]:[];
      path(p,'#081a29ad',3,dash);path(p,colors[i],state.selected===i?1.95:1.45,dash);
    });
    const q=project(point.xyz),other=project(points[1-state.point].xyz);
    if(Math.hypot(...sub(q,other))>9)disk(other,3.5,'#0e1f2a',white,1.3);
    glow(q,white,4.8);
    const iso=project(zero);
    if(Math.hypot(...sub(iso,q))>6) {
      const [x,y]=iso;
      line([[x-4,y],[x+4,y]],pale);line([[x,y-4],[x,y+4]],pale);
    }
    tag(point.name+' · 重建点',q,white,W<550?44:76,-25);
    views.forEach((v,i)=>{
      const p=project(add(v.source,mul(v.n,-40)));
      const dx=p[0]<W*.46?-62:62;
      tag('S'+v.series+' 源',p,colors[i],dx, i===1?4:-9,i);
    });
    const labs=views.map((v,i)=>({v,i,p:project(v.center)}));
    if(Math.abs(Math.sin(yaw))>.72){
      const side=Math.sin(yaw)>0?-1:1;
      const x=side*Math.max(...labs.map(r=>r.p[0]*side))+side*(W<550?56:105);
      let last=38;
      labs.sort((a,b)=>a.p[1]-b.p[1]).forEach(({v,i,p},j)=>{
        const y=clamp(Math.max(p[1],last+30),56,H-36-(2-j)*30);
        last=y;
        tag('S'+v.series+' 探测器',p,colors[i],x-p[0],y-p[1],i);
      });
      return;
    }
    labs.sort((a,b)=>a.p[0]-b.p[0]);
    let last=-100;
    labs.forEach((r,j)=>{
      const x=clamp(Math.max(last+78,r.p[0]),43,W-43-(2-j)*78);
      last=x;
      tag('S'+r.v.series+' 探测器',r.p,colors[r.i],x-r.p[0],Math.min(86,scale*83+21),r.i);
    });
  }
  function closeup() {
    grid();
    const {views,points}=state.model,p=points[state.point];
    views.forEach((v,i)=>{
      if(v.role==='target'&&!state.third)return;
      const dir=unit(sub(p.impacts[i],v.source));
      const foot=add(v.source,mul(dir,dot(dir,sub(p.xyz,v.source))));
      const ends=[add(foot,mul(dir,-130)),add(foot,mul(dir,130))];
      const dash=v.role==='target'?[9,6]:[];
      path(ends,colors[i]+'19',10,dash);path(ends,colors[i],i===state.selected?3:2,dash);
      const a=project(foot), d=unit(sub(project(ends[1]),a));
      const r=Math.min(W*.26,H*.29)*(i===1?.77:1);
      const pos=add(a,mul(d,-r));
      tag('S'+v.series+(i===1?' 检验':' 输入'),pos,colors[i],0,-15,i);
    });
    path(p.ends,dark,6);path(p.ends,white,2.7);
    p.ends.forEach((q,j)=>disk(project(q),5.3,colors[j*2],dark,2));
    const m=project(p.xyz);
    glow(m,white,5.4);
    tag(p.name+'　'+p.gap.toFixed(2)+' mm',m,white,Math.min(W*.25,133),14);
  }
  function beam() {
    const v=state.model.views[state.selected],s=scale*512, x=origin[0]-s/2,y=origin[1]-s/2;
    const col=colors[state.selected];
    c.fillStyle='#162838';c.fillRect(x,y,s,s);c.strokeStyle=col;c.lineWidth=1.5;c.strokeRect(x,y,s,s);
    const a=scale*62,w=388*scale;
    c.save();c.translate(x+a,y+a);
    overlay(c,w,v,state.surface,false,false);c.restore();
    c.strokeStyle='#9fb4c666';c.strokeRect(x+a,y+a,w,w);
    text('S'+v.series+'   ·   512 × 512   ·   原生投影',origin[0],y-14,col);
    text('○ 人工　＋ 标称回投',origin[0],y+s+14,white);
  }
  function render() {
    frame=0;
    const rect=canvas.getBoundingClientRect(),dpi=Math.min(window.devicePixelRatio||1,2);
    W=rect.width;H=rect.height;
    if(!W||!H)return;
    if(canvas.width!==Math.round(W*dpi)||canvas.height!==Math.round(H*dpi)){
      canvas.width=Math.round(W*dpi);canvas.height=Math.round(H*dpi);
    }
    c.setTransform(dpi,0,0,dpi,0,0);c.clearRect(0,0,W,H);c.lineCap='round';c.lineJoin='round';
    fit();hits=[];
    if(state.mode==='beam')beam();
    else {if(state.mode==='close')closeup();else overview();compass()}
  }
  function refresh(){if(!frame)frame=requestAnimationFrame(render)}
  function reset(){
    yaw=state.mode==='close'?-.22:state.mode==='top'?0:1.47;
    elevation=state.mode==='top'?PI/2:state.mode==='close'?.54:.77;
    pan=[0,0];zoom=1;refresh();
  }
  function resize(factor,at=[W/2,H/2]){
    const next=clamp(zoom*factor,.25,25);
    const delta=sub(at,[W/2,H*.51]);
    pan=add(mul(pan,next/zoom),mul(delta,1-next/zoom));zoom=next;refresh();
  }
  function rotate(dx,dy){
    yaw-=dx*.008;elevation=clamp(elevation+dy*.008,-PI/2,PI/2);refresh();
  }
  const xy=e=>{const box=canvas.getBoundingClientRect();return [e.clientX-box.left,e.clientY-box.top]};
  function pair(){
    const [a,b]=[...fingers.values()];
    return {mid:mul(add(a,b),.5),dist:Math.max(1,Math.hypot(...sub(a,b)))};
  }
  canvas.addEventListener('pointerdown',e=>{
    canvas.setPointerCapture(e.pointerId);
    const p=xy(e);fingers.set(e.pointerId,p);
    if(fingers.size>1){pinch=pair();drag=null}
    else drag={start:p,p,moved:false,move:e.shiftKey||e.button!==0||state.mode==='beam'};
  });
  canvas.addEventListener('pointermove',e=>{
    if(!fingers.has(e.pointerId))return;
    const p=xy(e);fingers.set(e.pointerId,p);
    if(fingers.size>1&&pinch){
      const next=pair();resize(next.dist/pinch.dist,pinch.mid);
      pan=add(pan,sub(next.mid,pinch.mid));pinch=next;return;
    }
    if(!drag)return;
    if(Math.hypot(...sub(p,drag.start))>3)drag.moved=true;
    if(!drag.moved)return;
    const d=sub(p,drag.p);drag.p=p;
    if(drag.move){pan=add(pan,d);refresh()}else rotate(...d);
  });
  function end(e){
    if(drag&&!drag.moved&&e.type==='pointerup'){
      const [x,y]=xy(e);
      const hit=hits.slice().reverse().find(a=>Math.abs(x-a.x)<a.w/2&&Math.abs(y-a.y)<a.h/2);
      if(hit)choose(hit.index);
    }
    fingers.delete(e.pointerId);drag=null;pinch=null;
  }
  for(const name of ['pointercancel','pointerup','lostpointercapture'])canvas.addEventListener(name,end);
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.addEventListener('wheel',e=>{
    e.preventDefault();resize(Math.exp(-clamp(e.deltaY,-140,140)*.0016),xy(e));
  },{passive:false});
  canvas.onkeydown=e=>{
    const d={ArrowLeft:[-10,0],ArrowRight:[10,0],ArrowUp:[0,-10],ArrowDown:[0,10]}[e.key];
    if(d){e.preventDefault();if(e.shiftKey||state.mode==='beam'){pan=add(pan,d);refresh()}else rotate(...d)}
    else if(e.key==='+'||e.key==='=')resize(1.2);
    else if(e.key==='-')resize(1/1.2);
    else if(e.key==='Home'){e.preventDefault();reset()}
  };
  new ResizeObserver(refresh).observe(canvas);reset();
  return {reset,refresh,resize};
};
