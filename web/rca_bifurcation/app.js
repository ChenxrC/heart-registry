const $=id=>document.getElementById(id), D=reviewData;
const images=D.shots.map(series=>series.map(raw=>{
 const src=document.createElement('canvas');src.width=src.height=512;
 const ctx=src.getContext('2d'),im=ctx.createImageData(512,512),s=atob(raw);
 if(s.length!==512*512)throw Error('影像尺寸错误');
 for(let i=0;i<s.length;i++){
  im.data.fill(s.charCodeAt(i),i*4,i*4+3);im.data[i*4+3]=255;
 }
 ctx.putImageData(im,0,0);return src;
}));
const empty=()=>({root:null,direction:null});
const records=D.tasks.map(({branch,frames})=>({branch,frames,views:[empty(),empty()],decision:null,note:''}));
const tasks=records.map((r,i)=>{
 const b=document.createElement('button');
 b.textContent=r.branch+'　'+r.frames.join(' / '); b.onclick=()=>select(i);
 $('tasks').append(b);return b;
});
let index=0,mode='root',zoom=true,timer=0,frame=[],dirty=false;
const historyStack=[],panels=[];
const rec=()=>records[index],target=()=>rec().frames;
const editing=()=>!timer&&frame.every((x,k)=>x===target()[k]);
const both=()=>rec().views.every(v=>v.root);
const press=(el,ok)=>el.setAttribute('aria-pressed',String(ok));
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const changed=()=>{dirty=true;$('message').textContent='有未导出的记录。可只完成一组，关闭或刷新前请导出。'};
function remember(){
 historyStack.push([index,JSON.parse(JSON.stringify(rec()))]);changed();
}
function stop(){
 clearInterval(timer);timer=0;
}
function select(i){
 stop();index=i;frame=target().slice();mode='root';
 $('note').value=rec().note;render();
}
function transform(k){
 const [x,y]=D.tasks[index].hints[k];
 if(!zoom)return {scale:736/512,left:144,top:0};
 return {scale:4,left:-4*clamp(x-112,0,256),top:-4*clamp(y-82,0,328)};
}
function draw(k){
 const p=panels[k],ctx=p.canvas.getContext('2d'),tr=transform(k);
 const {scale,left,top}=tr, pos=([x,y])=>[left+(x+.5)*scale,top+(y+.5)*scale];
 ctx.fillStyle='#070d16';ctx.fillRect(0,0,1024,736);
 ctx.drawImage(images[k][frame[k]-D.starts[k]],left,top,512*scale,512*scale);
 if(editing()){
  const {root,direction}=rec().views[k];
  if($('hint').checked){
   const [x,y]=pos(D.tasks[index].hints[k]),r=22*scale;
   ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);
   ctx.lineWidth=3;ctx.strokeStyle='#ffbd62';ctx.setLineDash([12,9]);ctx.stroke();ctx.setLineDash([]);
   ctx.fillStyle='#15120ade';ctx.fillRect(x-23,y-r-40,46,36);
   ctx.fillStyle='#ffcf87';ctx.font='bold 25px system-ui';ctx.textAlign='center';ctx.fillText(rec().branch,x,y-r-13);
  }
  if(root){
   const [x,y]=pos(root);
   if(direction){
    const [a,b]=pos(direction);
    ctx.strokeStyle='#ffdc7d';ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(a,b);ctx.lineWidth=3;ctx.stroke();
    ctx.beginPath();ctx.arc(a,b,8,0,2*Math.PI);ctx.stroke();
   }
   ctx.lineWidth=3;ctx.strokeStyle='#6bffe2';ctx.beginPath();ctx.arc(x,y,10,0,2*Math.PI);ctx.stroke();
   ctx.fillStyle='#6bffe2';ctx.fillRect(x-2,y-2,4,4);
  }
 }
 p.title.textContent='S'+(k+1)+'　帧 '+frame[k];
 p.state.textContent=editing()?'目标帧':'只读浏览　·　目标帧 '+target()[k];
 p.state.classList.toggle('browsing',!editing());p.canvas.classList.toggle('locked',!editing());
 p.prev.disabled=frame[k]===D.starts[k];p.after.disabled=frame[k]===D.starts[k]+images[k].length-1;
 const view=rec().views[k];
 p.xy.textContent=editing()?(view.root?'根部 '+view.root.join(', ')+(view.direction?'　方向 '+view.direction.join(', '):''):'待点选根部'):'浏览中，点位保留在目标帧';
 p.clear.disabled=!editing()||!view.root;
}
function render(){
 const count=records.filter(r=>r.decision).length;
 $('count').textContent='已判断 '+count+' / '+records.length;
 tasks.forEach((b,i)=>{press(b,i===index);b.classList.toggle('done',!!records[i].decision)});
 $('step').textContent=!editing()?'浏览相邻帧':both()?'2　判断对应关系':'1　点分叉根部';
 $('instruction').textContent=!editing()?'观察侧支从哪里分出。回到目标帧后才可点选。':
 mode==='direction'?'在两图中沿同一侧支各点一个稍远的中心点。看不清可跳过。':
 both()?'检查绿色点的位置，点错可重选。可选填方向，再在下方给出判断。':
 '在两图上分别点主干与侧支中心线的交会处。橙圈仅提示范围，不必点圆心。';
 press($('root'),mode==='root');press($('direction'),mode==='direction');
 $('root').disabled=!editing();$('direction').disabled=!editing()||!both();
 $('reset').disabled=editing();$('zoom').textContent=zoom?'看全图':'放大分叉';
 $('loop').textContent=timer?'暂停浏览':'播放前后帧';
 $('status').textContent=rec().decision?'已记录，可修改':both()?'请选择':'看不清可跳过点选';
 for(const btn of document.querySelectorAll('[data-choice]')){
  press(btn,btn.dataset.choice===rec().decision);
  btn.disabled=!editing()||(btn.dataset.choice==='same'&&!both());
 }
 $('save').disabled=!records.some(r=>r.decision||r.note||r.views.some(v=>v.root));
 $('undo').disabled=!historyStack.length;
 $('next').textContent=count===records.length?'导出 JSON':'下一组 →';
 draw(0);draw(1);
}
for(let k=0;k<2;k++){
 const article=$('panel').content.firstElementChild.cloneNode(true);
 $('pair').append(article);
 const [canvas,title,state,xy,prev,after,clear]=['canvas','strong','.state','.xy','.prev','.after','.clear'].map(s=>article.querySelector(s));
 panels.push({canvas,title,state,xy,prev,after,clear});
 canvas.setAttribute('aria-label','S'+(k+1)+' 原片点选区');
 function browse(delta){stop();frame[k]+=delta;render()}
 prev.onclick=()=>browse(-1);after.onclick=()=>browse(1);
 canvas.onclick=e=>{
  if(!editing())return;
  const rect=canvas.getBoundingClientRect(),{left,top,scale}=transform(k);
  const point=[((e.clientX-rect.left)*1024/rect.width-left)/scale,
               ((e.clientY-rect.top)*736/rect.height-top)/scale];
  if(point.some(v=>v<0||v>=512))return;
  const v=rec().views[k],xy=point.map(Math.floor);
  if(mode==='direction'&&(!v.root||Math.hypot(...xy.map((q,i)=>q-v.root[i]))<3)){
   $('message').textContent='方向点请选在离开根部后的侧支上。';return;
  }
  remember();rec().decision=null;
  v[mode]=xy;
  if(mode==='root')v.direction=null;
  render();
 };
 clear.onclick=()=>{remember();rec().views[k]=empty();rec().decision=null;mode='root';render()};
}
$('hint').onchange=render;
$('zoom').onclick=()=>{zoom=!zoom;render()};
$('reset').onclick=()=>{stop();frame=target().slice();render()};
$('loop').onclick=()=>{
 if(timer){stop();render();return}
 let i=0;
 function step(){const d=[-1,0,1,0][i++%4];frame=target().map(t=>t+d);render()}
 timer=setInterval(step,460);step();
};
$('direction').onclick=()=>{mode='direction';render()};
$('root').onclick=()=>{mode='root';render()};
$('note').oninput=()=>{rec().note=$('note').value;changed();$('save').disabled=false};
$('undo').onclick=()=>{
 const [i,r]=historyStack.pop();r.note=records[i].note;records[i]=r;changed();select(i);
};
for(const btn of document.querySelectorAll('[data-choice]'))btn.onclick=()=>{
 remember();rec().decision=btn.dataset.choice;render();
};
$('next').onclick=()=>{
 if(records.every(r=>r.decision)){$('save').click();return}
 let next=(index+1)%3;
 while(records[next].decision)next=(next+1)%3;
 select(next);
};
$('save').onclick=()=>{
 const result={schema:'rca_bifurcation_review_v1',source_sha256:D.source_sha256,frame_base:0,
  image_size:[512,512],coordinate_system:'native xy, zero-based pixel centres, x right y down',
  view_order:['S1','S2'],phase_confirmed:false,geometry_accepted:false,clinical_use:false,
  records:records.map(r=>({...r,paired_root_confirmed:r.decision==='same'&&r.views.every(v=>!!v.root)}))};
 const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}));
 const a=document.createElement('a');a.download='rca_bifurcation_review.json';a.href=url;document.body.append(a);a.click();a.remove();
 setTimeout(()=>URL.revokeObjectURL(url),5000);
 dirty=false;$('message').textContent='已请求下载 rca_bifurcation_review.json。请确认文件已保存后再关闭页面。';
};
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=true}});
select(0);
