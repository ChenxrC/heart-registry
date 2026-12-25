'use strict';
(() => {
  const $=id=>document.getElementById(id);
  const say=(id,v)=>$(id).textContent=v;
  const signed=x=>(x>0?'+':'')+x.toFixed(2);
  const colors=['#6cbcff','#ffbc67','#63e1bc'];
  const state={colors,pictures:{},case:'A',model:null,point:0,selected:1,mode:'all',
               surface:true,third:true,cone:true,translated:false};
  let scene;
  const models={};
  function button(parent, name, value, color) {
    const el=document.createElement('button');
    el.type='button';el.value=String(value);el.textContent=name;
    if(color)el.style.setProperty('--cam',color);
    $(parent).append(el);return el;
  }
  function bind(id,fn){
    $(id).addEventListener('click',e=>{
      const b=e.target.closest('button');
      if(b&&!b.disabled)fn(b.value);
    });
  }
  function pressed(id,value){
    for(const btn of $(id).children)btn.setAttribute('aria-pressed',String(btn.value===String(value)));
  }
  function drawOverlay(ctx,size,v,photo,plain,adjusted){
    const index=state.model.views.indexOf(v);
    if(photo)ctx.drawImage(state.pictures[v.key],0,0,size,size);
    if(plain)return;
    const pixel=p=>p.map(x=>(x-61.5)*size/388);
    ctx.save();ctx.scale(size/360,size/360);
    for(const j of [1-state.point,state.point]){
      const p=state.model.points[j];
      const screen=q=>pixel(q).map(n=>n*360/size);
      const [x,y]=screen(p.observed[index]);
      const [u,w]=screen((adjusted?p.shifted:p.predicted)[index]);
      ctx.globalAlpha=j===state.point?1:.63;
      const gap=Math.hypot(u-x,w-y);
      const stroke=(color,lw)=>{
        ctx.strokeStyle='#071827';ctx.lineWidth=lw+2.5;ctx.stroke();
        ctx.strokeStyle=color;ctx.lineWidth=lw;ctx.stroke();
      };
      if(gap>11){
        ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,w);stroke('#fff',1.7);
      }
      ctx.beginPath();ctx.arc(x,y,gap<11?8:6,0,2*Math.PI);stroke('#69ffcd',2.3);
      const r=gap<11?3.8:5.5;
      ctx.beginPath();ctx.moveTo(u-r,w);ctx.lineTo(u+r,w);ctx.moveTo(u,w-r);ctx.lineTo(u,w+r);stroke('#ffba48',2.5);
      const lx=Math.min(325,Math.max(x,u)+13),ly=Math.max(3,Math.min(332,(y+w)*.5-11));
      ctx.beginPath();ctx.roundRect(lx,ly,29,22,4);ctx.fillStyle='#081826e8';ctx.fill();
      ctx.fillStyle='white';ctx.font='600 13px "Segoe UI",sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
      ctx.fillText(p.name,lx+14.5,ly+11);
    }
    ctx.restore();
  }
  function inspect(){
    const {model,selected:i,point:j}=state, v=model.views[i], p=model.points[j];
    const target=v.role==='target',shifted=target&&state.translated;
    say('caption','S'+v.series+'　·　第 '+v.frame+' 帧　·　'+(target?'检验视角':'重建输入'));
    const canvas=$('overlay');
    drawOverlay(canvas.getContext('2d'),canvas.width,v,true,$('plain').checked,shifted);
    const err=pos=>Math.hypot(...pos.map((x,k)=>x-p.observed[i][k]));
    const raw=err(p.predicted[i]), after=err(p.shifted[i]);
    for(const b of $('correct').children)b.disabled=!target;
    pressed('correct',shifted?1:0);
    say('errorLabel',p.name+' · '+(target?(shifted?'平移后偏差':'原始回投偏差'):'输入残差'));
    say('error',(shifted?after:raw).toFixed(2)+' px');
    const [dx,dy]=model.audit.shift_xy;
    let note='两幅输入图用于重建。选择 S'+model.audit.target_series+' 可切换检验图的投影平移。';
    if(target){
      note=(j===0?'P1 偏差 '+raw.toFixed(2)+' → '+after.toFixed(2)+' px。':'P2 用于拟合，平移后按定义重合。')
        +'投影平移 ('+signed(dx)+', '+signed(dy)+') px，机位不变。';
    }
    say('explain',note);
  }
  function render(reset=false) {
    const {model,point:j,mode:m,selected:i}=state,p=model.points[j];
    pressed('groups',state.case);pressed('presets',m);pressed('views',i);pressed('cards',i);pressed('marks',j);
    say('rayAngle',m==='beam'?'原图坐标 · 无平移':p.name+' 射线夹角 '+p.angle.toFixed(2)+'°');
    say('gap',m==='beam'?'源探距 '+model.views[i].sid+' mm':'两射线间距 '+p.gap.toFixed(2)+' mm');
    say('hint',m==='beam'?'拖动平移　滚轮缩放':'拖动旋转　滚轮缩放　Shift 拖动平移');
    $('cone').disabled=m==='close'||m==='beam';
    $('surface').disabled=m==='close';$('third').disabled=m==='beam';
    const label=state.case+' 组，'+model.audit.inputs+' 重建，S'+model.audit.target_series+' 检验。';
    say('fact',label+'当前 '+p.name+' 的模型坐标为 ('+p.xyz.map(n=>n.toFixed(2)).join(', ')+') mm。'
      +(state.case==='B'?'第 29 帧是事后候选，本页使用人工第 28 帧。':'重复角度的背景位移未用于跨角度校正。'));
    inspect();
    if(reset)scene.reset();else scene.refresh();
  }
  function select(n){state.selected=Number(n);render(state.mode==='beam')}
  function setGroup(label) {
    const model=models[label];
    state.model=model;state.case=label;state.selected=1;
    $('views').replaceChildren();$('cards').replaceChildren();
    model.views.forEach((v,i)=>{
      const name='S'+v.series, color=colors[i], role=v.role==='target'?'检验视角':'重建输入';
      button('views',name,i,color);
      const card=button('cards','',i,color);card.className='card';
      const top=document.createElement('span');top.className='top';
      const series=document.createElement('b');series.textContent=name;
      const badge=document.createElement('span');badge.className='role';badge.textContent=role;
      top.append(series,badge,'第 '+v.frame+' 帧');card.append(top);
      function data(key,val){
        const row=document.createElement('span');row.className='data';
        for(const s of [key,val]){
          const part=document.createElement('span');part.textContent=s;row.append(part);
        }
        card.append(row);
      }
      data('主角 / 次角',v.angles.map(x=>signed(x)+'°').join(' / '));
      data('源探距',v.sid+' mm');
      data('射线源',v.source.map(n=>n.toFixed(1)).join('，'));
      data('探测器中心',v.center.map(n=>n.toFixed(1)).join('，'));
    });
    render(true);
  }
  async function start(){
    if(window.DUAL.sha256.parent_data!==window.RCA_GEOMETRY.source_sha256||
       window.DUAL.camera_calibrated!==false||window.DUAL.phase_verified!==false)throw Error('数据版本不匹配');
    for(const g of window.DUAL.groups){
      const model=window.CameraMath.build(g,window.RCA_GEOMETRY.groups[g.label]);
      if(model.views[1].role!=='target')throw Error('检验视角顺序不符');
      models[g.label]={...model,audit:g};
      await Promise.all(model.views.map(async v=>{
        const img=new Image();
        img.src='data:image/png;base64,'+window.AUDIT.images[v.key];await img.decode();
        if(img.width!==240||img.height!==240)throw Error('预览尺寸不符');
        state.pictures[v.key]=img;
      }));
    }
    $('load').hidden=true;$('ready').hidden=false;
    scene=window.CameraScene($('scene'),state,select,drawOverlay);
    bind('groups',setGroup);bind('cards',select);bind('views',select);
    bind('marks',j=>{state.point=Number(j);render(state.mode==='close')});
    bind('presets',mode=>{state.mode=mode;render(true)});
    bind('correct',n=>{state.translated=n==='1';inspect()});
    $('plain').onchange=inspect;
    for(const id of ['cone','surface','third']){
      $(id).onchange=()=>{state[id]=$(id).checked;scene.refresh()};
    }
    $('home').onclick=scene.reset;$('in').onclick=()=>scene.resize(1.27);$('out').onclick=()=>scene.resize(1/1.27);
    const stage=$('stage');
    function fullLabel(){
      const on=document.fullscreenElement||stage.classList.contains('expanded');
      $('full').title=on?'退出全屏':'展开场景';$('full').setAttribute('aria-label',$('full').title);
    }
    $('full').onclick=async()=>{
      if(document.fullscreenElement)await document.exitFullscreen();
      else if(stage.classList.contains('expanded'))stage.classList.remove('expanded');
      else try{await stage.requestFullscreen()}catch{stage.classList.add('expanded')}
      fullLabel();
    };
    document.addEventListener('fullscreenchange',fullLabel);
    document.addEventListener('keydown',e=>{if(e.key==='Escape'){stage.classList.remove('expanded');fullLabel()}});
    const hash=location.hash.slice(1).split('-');
    if(hash[1]==='close')state.mode='close';
    setGroup(hash[0]==='B'?'B':'A');
    document.body.dataset.ready='true';
  }
  start().catch(err=>{
    $('ready').hidden=true;$('load').hidden=false;
    say('load','几何或预览核对未通过。请保留本页相邻的 rca_landmark_02、rca_dual_result_01 及 rca_second_branch_01 文件夹。');
    console.error(err);
  });
})();
