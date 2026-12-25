'use strict';
const $=id=>document.getElementById(id);
const {r,images}=window.STUDY, fit=r.fit, rows=fit.spatial.held, temporal=fit.temporal;
const avg=list=>list.reduce((a,b)=>a+b,0)/list.length;
const num=(n,d=3)=>n.toFixed(d);
const swap=(a,b,d=3)=>num(a,d)+' → '+num(b,d);
let tab='projection', index=0, paired=0, timer;
async function decode(obj){
  await Promise.all(Object.keys(obj).map(async k=>{
    if(typeof obj[k]==='string'){
      const img=new Image();
      img.src=obj[k];await img.decode();obj[k]=img;
    }else await decode(obj[k]);
  }));
}
function phaseTable(){
  $('match').textContent='7 帧中有 '+r.phase.own_best_count+' 帧在同帧时误差最小。其他帧的实拍变化可以由另一时刻更好地解释。';
  const tr=$('phase').tHead.insertRow();
  for(const col of ['实拍 / CT','01','02','03','04','05','06','07']){
    const th=document.createElement('th');th.textContent=col;tr.appendChild(th);
  }
  const matrix=r.phase.gray_rmse,lo=Math.min(...matrix.flat()),hi=Math.max(...matrix.flat());
  matrix.forEach((values,i)=>{
    const row=$('phase').tBodies[0].insertRow();
    const th=document.createElement('th');th.textContent='0'+(i+1);row.appendChild(th);
    values.forEach((v,j)=>{
      const b=document.createElement('button');
      b.textContent=num(v,2);b.dataset.pair=i+'_'+j;
      b.title='实拍 '+(i+1)+'　模型 '+(j+1)+'　RMSE '+num(v);
      b.style.backgroundColor='rgba(22,157,143,'+(.04+.70*(hi-v)/Math.max(.0001,hi-lo))+')';
      if(r.phase.nearest_1based[i]===j+1)b.className='best';
      b.onclick=()=>{
        pause();index=i;paired=j;$('layer').value='full';$('mix').value=0;
        document.querySelector('[data-tab=projection]').click();
        document.querySelector('nav').scrollIntoView({block:'start'});
      };
      row.insertCell().appendChild(b);
    });
  });
}
function table(){
  phaseTable();
  const e=r.evidence.mean;
  $('static').textContent=['original','common','adjusted'].map(k=>num(avg(rows[k]))).join(' → ');
  for(const [key,o] of [['dyn',temporal.held],['omit',temporal.omit]]){
    $(key).textContent=swap(o.static_rmse,o.motion_rmse,2)+'　−'+num((1-o.motion_rmse/o.static_rmse)*100,1)+'%';
  }
  const pct=n=>num(n*100,1)+'%';
  $('meaning').textContent='人工线内平均比外环暗 '+num(e.raw.contrast,1)+' 级。上缘带中，心肌和心腔覆盖 '+pct(e.fixed.upper_coverage.card)+'，加上大血管也只覆盖 '+pct(e.fixed.upper_coverage.combined)+'。人工线仅作事后比较，未用于拟合。';
  const items=[
    ['仅心肌与心腔覆盖率',x=>pct(x.coverage.card)],
    ['加入大血管后覆盖率',x=>pct(x.coverage.combined)],
    ['加入大血管后 Dice',x=>num(x.dice.combined)],
    ['全胸低频相关',x=>num(x.ncc.low.full)],
    ['心脏与大血管低频相关',x=>num(x.ncc.low.combined)],
    ['全胸带通相关',x=>num(x.ncc.bandpass.full)]
  ];
  for(const [name,fn] of items){
    const row=$('evidence').insertRow();
    for(const value of [name,fn(e.fixed),fn(e.adjusted)])row.insertCell().textContent=value;
  }
  for(let i=0;i<7;i++){
    const o=temporal.omit.rows.find(x=>x.index===i);
    const row=document.querySelector('#perframe tbody').insertRow();
    const btn=document.createElement('button');btn.textContent='0'+(i+1);
    row.insertCell().appendChild(btn);
    for(const t of [num(rows.original[i]),num(rows.adjusted[i]),o?swap(o.static_rmse,o.motion_rmse,2):'—'])row.insertCell().textContent=t;
    row.onclick=()=>{pause();seek(i);};
  }
  $('limits').textContent='单例探索性结果，已在本例调整搜索范围。共同位移参数约向右 '+num(fit.base[0],1)+'、向上 '+num(-fit.base[1],1)+' 模型毫米，可能含体位、呼吸和相机偏差。运动只在局部 CT 内估计，沿探测器法向固定。无 ECG 同步证据。所有数值只评估投影匹配，不能推断三维定位精度。';
}
function draw(){
  const f=images.frames[index],layer=$('layer').value, isCT=tab==='ct',proj=tab==='projection';
  const mix=proj?Number($('mix').value)/100:0;
  $('pct').textContent=Math.round(100*mix)+'%';
  $('bar').hidden=isCT;
  $('choose').hidden=$('blend').hidden=!proj;
  $('commonLabel').hidden=!proj||layer!=='full';
  $('reset').hidden=!proj||paired===index;
  document.querySelectorAll('[data-pair]').forEach(b=>b.classList.toggle('current',b.dataset.pair===index+'_'+paired));
  const label=$('layer').selectedOptions[0].text;
  let names,panels,note;
  if(proj){
    const useCommon=layer==='full'&&$('common').checked;
    panels=[f.raw,useCommon?images.common:images.still[layer],images.frames[paired][layer]];
    names=['实拍 S7 · 0'+(index+1),useCommon?'共同校正 · 全胸 CT':'原 CT · '+label,'随帧调整 0'+(paired+1)+' · '+label];
    note='同一层在所有时刻使用固定显示窗。'+(layer==='full'?'骨性相机保持固定，局部 CT 随帧调整。':'分层图展示射线积分贡献，组织重叠时可同时投到同一像素。');
  }else if(!isCT){
    panels=[f.measured,f.predicted,f.error];
    names=['实拍变化','CT 预测变化','实拍减预测'];
    note='各帧减去七帧均值，平滑后统一放大 8 倍显示。白色表示变亮，黑色表示变暗。下方误差单独在留出区计算。';
  }else{
    panels=[images.ct,f.ct,f.ctdiff];names=['原始 CT','局部形变后 CT','绝对变化 × 2'];
    note='原 CT 轴位第 '+(r.geometry.slice_z_index+1)+' 层，同一裁剪框和灰度窗。右侧是窗内的绝对灰度差，显示值放大 2 倍。';
  }
  document.querySelectorAll('figure').forEach((figure,k)=>{
    figure.querySelector('span').textContent=names[k];
    const canvas=figure.querySelector('canvas'),ctx=canvas.getContext('2d');
    const z=(!isCT&&$('zoom').checked)?[95,156,330,330]:[0,0,512,512];
    ctx.fillStyle='#020509';ctx.fillRect(0,0,640,640);
    if(isCT){
      const h=640*panels[k].height/panels[k].width;
      ctx.drawImage(panels[k],0,(640-h)/2,640,h);return;
    }
    const paint=img=>ctx.drawImage(img,...z,0,0,640,640);
    paint(panels[k]);
    if(mix&&k>0){ctx.globalAlpha=mix;paint(f.raw);ctx.globalAlpha=1;}
    if($('area').checked)paint(images.mask);
    if($('outline').checked){
      ctx.beginPath();
      r.arcs[index].forEach(([x,y],j)=>ctx[j?'lineTo':'moveTo']((x+.5-z[0])*640/z[2],(y+.5-z[1])*640/z[3]));
      ctx.lineWidth=4.5;ctx.strokeStyle='rgba(8,34,39,.52)';ctx.stroke();
      ctx.lineWidth=2.1;ctx.strokeStyle='#55ffda';ctx.stroke();
    }
  });
  if(proj&&paired!==index)note="跨时刻比较 · 实拍 0"+(index+1)+" 对模型 0"+(paired+1)+"，留出区动态误差 "+num(r.phase.gray_rmse[index][paired])+" 灰度级。人工线来自实拍帧。";
  if(!isCT&&$('area').checked)note+=' 蓝色为拟合区，橙色为留出区，之间有缓冲带。';
  if(!isCT&&$('outline').checked&&r.evidence.frames[index].proper_crossings)note+=' 本帧手绘线有局部交叉，已保留。';
  $('note').textContent=note;
  $('frame').value=index;
  $('stamp').textContent='0'+(index+1)+' / 07　'+Math.round(index*r.frame_ms)+' ms';
  document.querySelectorAll('#perframe tbody tr').forEach((row,j)=>row.classList.toggle('active',j===index));
}
function seek(i){index=(i+7)%7;paired=index;draw();}
function pause(){clearInterval(timer);timer=null;$('play').textContent='▶ 播放';}
function play(){pause();$('play').textContent='Ⅱ 暂停';timer=setInterval(()=>seek(index+1),r.frame_ms/Number($('rate').value));}
async function start(){
  await decode(images);
  table();draw();
  for(const item of document.querySelectorAll('[data-tab]')){
    item.onclick=()=>{
      tab=item.dataset.tab;if(tab!=='projection')paired=index;
      document.querySelectorAll('[data-tab]').forEach(x=>x.setAttribute('aria-pressed',String(x===item)));
      draw();
    };
  }
  $('reset').onclick=()=>seek(index);
  $('frame').oninput=()=>{pause();seek(Number($('frame').value))};
  $('prev').onclick=()=>{pause();seek(index-1)};
  $('next').onclick=()=>{pause();seek(index+1)};
  $('play').onclick=()=>timer?pause():play();
  $('rate').onchange=()=>{if(timer)play()};
  for(const id of ['mix','layer','area','zoom','outline','common'])$(id).oninput=draw;
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
  document.body.dataset.ready='true';
}
start().catch(err=>{$('error').textContent='影像载入失败，请检查本地文件。';throw err});
