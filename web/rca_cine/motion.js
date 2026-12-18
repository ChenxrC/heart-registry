'use strict';
// Positions and velocities use the same material point order in each view.
// The offline fit limits both tangents in detector space and preserves depth.
function poseAt(v,time){
 const left=Math.floor(time),t=time-left,a=v.frames[left],b=v.frames[left+1];
 if(!a||t===0||!b)return a||null;
 const blend=t*t*(3-2*t),m=t*(1-t)*(1-t),n=-t*t*(1-t);
 const path=new Array(a.path.length),arc=new Float64Array(path.length);
 for(let i=0;i<path.length;i++){
  const p=a.path[i],q=b.path[i],u=a.tangent[i],w=b.tangent[i];
  const r=path[i]=[
   p[0]+(q[0]-p[0])*blend+u[0]*m+w[0]*n,
   p[1]+(q[1]-p[1])*blend+u[1]*m+w[1]*n,
   p[2]+(q[2]-p[2])*blend+u[2]*m+w[2]*n
  ];
  if(i){
   const prev=path[i-1];
   arc[i]=arc[i-1]+Math.hypot(r[0]-prev[0],r[1]-prev[1],r[2]-prev[2]);
  }
 }
 return {path,arc,interpolated:true};
}

// Never join the last observation to the first or bridge a missing observation.
function advanceClock(pane,lo,hi,delta,reflect){
 const span=hi-lo;
 if(reflect){
  const x=pane.time-lo;
  const phase=((pane.reverse?2*span-x:x)+delta)%(2*span);
  pane.reverse=phase>=span;
  pane.time=lo+(pane.reverse?2*span-phase:phase);
 }else{
  pane.reverse=false;
  pane.time=lo+(pane.time-lo+delta)%(span+1);
 }
}

function sampleClock(pane,v,smooth,reflect){
 const i=Math.floor(pane.time);
 const between=smooth&&v.frames[i]&&v.frames[i+1];
 // The raw image, its trace and the wire on that image share one native time.
 // In mirrored playback the last frame has no hold interval after it.
 pane.index=between||reflect?Math.round(pane.time):i;
 pane.sample=between?pane.time:pane.index;
}
