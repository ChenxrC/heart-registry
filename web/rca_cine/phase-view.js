'use strict';
const phase=window.PHASE;
const comparing=()=>document.body.classList.contains('compare');
const offsetLabel=n=>n>0?'+'+n:String(n);
let pairing=phase.best,wantJoint=true;
const jointWindow=()=>window.JOINT[$('match').value];
const useJoint=()=>!!jointWindow()&&(wantJoint||comparing());
const jointSet=()=>useJoint()?jointWindow()[$('timemap').value]:null;
const jointKey=()=>jointSet()?.frames[panes[0].index];
function refreshMethod(){
 const bundle=jointWindow();
 $('timemap').disabled=!useJoint();
 document.querySelector('[data-source="2"]').disabled=!bundle;
 if(pairing){
  const warped=useJoint()&&$('timemap').value==='warp';
  const r=warped?bundle.time.warped_r:pairing.r;
  $('phaseScore').textContent=pairing.count+' 对原帧　'+(warped?'插值 ':'')+'间距 r = '+r.toFixed(3);
 }
 panes.forEach(p=>p.shown=-1);
}

function boundsFor(v){
 if(!pairing)return segment()?[v.first,v.last]:[0,v.count-1];
 const lag=v.series===2?pairing.lag:0;
 return [pairing.first+lag,pairing.last+lag];
}
function pairClocks(master){
 if(!pairing)return;
 const other=panes[1-master];
 other.time=panes[master].time+(master===0?1:-1)*pairing.lag;
 other.reverse=panes[master].reverse;
}
function applyMatch(){
 pairing=phase[$('match').value]||null;
 if(pairing&&$('scope').value==='all')$('scope').value='bounce';
 if(pairing){
  panes[0].time=clamp(panes[0].time,pairing.first,pairing.last);
  pairClocks(0);
 }else{
  panes.forEach((pane,k)=>{pane.time=clamp(pane.time,...boundsFor(C[k]))});
 }
 const score=$('phaseScore');
 if(pairing){
  const {first,last,lag,count,r}=pairing;
  $('windows').textContent='S1  '+first+'–'+last+'　↔　S2  '+(first+lag)+'–'+(last+lag);
  score.textContent=count+' 对原帧　间距 r = '+r.toFixed(3);
 }else{
  $('windows').textContent='两路各自循环';score.textContent='未配对';
 }
 panes.forEach(p=>p.shown=-1);
 refreshMethod();selectFrame();update(distance);
}
function initPairing(){
 $('timemap').onchange=()=>{refreshMethod();selectFrame();update(distance)};
 for(const [name,label] of [['best','主'],['alternative','备']]){
  const bundle=window.JOINT[name];
  for(const mode of ['fixed','warp']){
   const frames=Object.values(bundle[mode].frames);
   const mean=k=>frames.reduce((a,v)=>a+v.mean[k],0)/frames.length;
   const tr=$('jointStats').insertRow();
   const r=mode==='fixed'?bundle.time.fixed_r:bundle.time.warped_r;
   for(const val of [label+(mode==='fixed'?' · 固定':' · 非线性'),r.toFixed(3),mean(0).toFixed(2),mean(1).toFixed(2)])tr.insertCell().textContent=val;
  }
 }
 const check=phase.best.fixed_window;
 if(check){
  const i=check.s1_indices;
  $('fairCheck').textContent='固定 S1 第 '+i[0]+'–'+i.at(-1)+' 帧比较，同帧号的间距相关系数为 '+
    check.equal_index_r.span_px.toFixed(3)+'，主候选为 '+check.paired_r.span_px.toFixed(3)+
    '。这段数据也参与了偏移选择。';
 }
 for(const [key,title] of [['best','主候选'],['alternative','备选']]){
  const lag=phase[key].lag;
  $('match').querySelector('[value='+key+']').textContent=title+' · S2 '+offsetLabel(lag)+' 帧';
 }
 for(const row of phase.candidates){
  const tr=$('lags').insertRow();
  for(const value of [offsetLabel(row.lag),row.count,row.r.toFixed(3),
       row.bend_r?.toFixed(3)??'—',row.support_pairs+'/'+row.count])tr.insertCell().textContent=value;
 }
 $('match').onchange=applyMatch;
 function layout(compare){
  if(comparing()===compare)return;
  document.body.classList.toggle('compare',compare);
  $('compare').classList.toggle('active',compare);$('model').classList.toggle('active',!compare);
  refreshMethod();selectFrame();update(distance);
 }
 $('compare').onclick=()=>layout(true);
 $('model').onclick=()=>layout(false);
 $('plot').onclick=e=>{
  if(!pairing)return;
  const box=e.target.getBoundingClientRect();
  const t=clamp(((e.clientX-box.left)/box.width*1100-28)/1044,0,1);
  const [lo,hi]=boundsFor(C[driver]);
  showFrame(Math.round(lo+t*(hi-lo)));
 };
 applyMatch();
}
function markBranches(ctx,points){
 if(!points)return;
 const {a,b,c,d}=points;
 const included=jointKey()?.used||[];
 ctx.save();
 if(b){
  ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);
  ctx.lineWidth=1.5;ctx.strokeStyle='#ffffffcf';ctx.setLineDash([6,6]);ctx.stroke();
 }
 for(const [p,tag,color] of [[a,'A','#ffd477'],[b,'B','#69e8ed'],[c,'C','#bba5ff'],[d,'D','#f995c9']]){
  if(!p)continue;
  const [x,y]=p;
  ctx.setLineDash(included.includes(tag.toLowerCase())?[]:[6,4]);
  ctx.beginPath();ctx.arc(x,y,10,0,2*Math.PI);
  ctx.lineWidth=5;ctx.strokeStyle='#0c1d28';ctx.stroke();
  ctx.lineWidth=2.8;ctx.strokeStyle=color;ctx.stroke();
  ctx.setLineDash([]);ctx.fillStyle=color;ctx.fillRect(x-2,y-2,4,4);
  const dx=(tag==='A'&&x>42)||tag==='D'?-25:25,dy=tag==='D'?25:-22;
  ctx.beginPath();ctx.arc(x+dx,y+dy,13,0,2*Math.PI);ctx.fill();
  ctx.fillStyle='#0b1c28';ctx.font='bold 16px Arial';ctx.textAlign='center';
  ctx.fillText(tag,x+dx,y+dy+5.5);
 }
 ctx.restore();
}
function drawPhasePlot(){
 if(!comparing())return;
 const host=$('plot'),c=host.getContext('2d');
 c.clearRect(0,0,1100,140);
 if(!pairing){
  c.fillStyle='#b0c3d1';c.font='26px "Microsoft YaHei",sans-serif';
  c.fillText('独立回放中，选择配对窗口查看曲线',24,78);
  return;
 }
 const {count,first,lag}=pairing;
 const left=28,step=1044/(count-1);
 const x=left+clamp(panes[0].sample-first,0,count-1)*step;
 c.lineWidth=2;c.strokeStyle='#43596d';c.beginPath();c.moveTo(left,70);c.lineTo(1072,70);c.stroke();
 c.strokeStyle='#adbed0';c.beginPath();c.moveTo(x,0);c.lineTo(x,140);c.stroke();
 for(const k of [0,1]){
  const start=first+k*lag;
  const data=Array.from({length:count},(_,i)=>phase.observations[k][i+start].span_px);
  const mean=data.reduce((s,v)=>s+v,0)/count;
  const sd=Math.sqrt(data.reduce((s,v)=>s+(v-mean)**2,0)/count);
  const ys=data.map(v=>70-(v-mean)/sd*30);
  c.lineWidth=4;c.strokeStyle=c.fillStyle=k?'#ffd477':'#69e8ed';
  c.beginPath();ys.forEach((y,i)=>c.lineTo(left+i*step,y));c.stroke();
  ys.forEach((y,i)=>{
   c.beginPath();c.arc(left+i*step,y,panes[k].index===i+start?8:4,0,Math.PI*2);c.fill();
  });
 }
}
