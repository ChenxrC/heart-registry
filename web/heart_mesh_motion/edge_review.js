(function(root,factory){const shared=typeof module==='object'&&module.exports?require('../../experiments/heart_mesh_dynamic/probes/bone_correspondence_review.js'):root.S7ReviewCore;const api=factory(shared);if(typeof module==='object'&&module.exports)module.exports=api;else root.HeartEdgeReview=api;})(globalThis,function(shared){
'use strict';
const copy=value=>JSON.parse(JSON.stringify(value));
const coordinates='0-based native pixel centers; x=column/right, y=row/down';
const falseFlags=['independent_blinded_truth','automatic_edges_used_as_truth','anatomical_identity_verified','absolute_geometry_accepted','clinical_validation','real_patient_mesh_fit_executed','heart_motion_reconstructed'];
function point(p,hw){if(!Array.isArray(p)||p.length!==2||!p.every(Number.isFinite)||p[0]<0||p[1]<0||p[0]>hw[1]-1||p[1]>hw[0]-1)throw Error('请在实际原图内记录原生坐标');return p;}
function inwardNormals(points,side){
 if(!Array.isArray(points)||points.length<2||points.length>4096||!Array.isArray(side)||side.length!==2||!side.every(Number.isFinite))throw Error('每段心缘至少两点，并指定心内侧一点');
 return points.slice(1).map((b,i)=>{const a=points[i];if(![...a,...b].every(Number.isFinite))throw Error('心缘坐标无效');const dx=b[0]-a[0],dy=b[1]-a[1],length=Math.hypot(dx,dy);if(length<1e-6)throw Error('相邻两点不能相同');const n=[-dy/length,dx/length],dot=(side[0]-(a[0]+b[0])/2)*n[0]+(side[1]-(a[1]+b[1])/2)*n[1];if(Math.abs(dot)<.5)throw Error('心内侧点过于靠近边缘；请选在整段心缘的心脏一侧');return n.map(x=>{const v=x*(dot>0?1:-1);return v===0?0:v;});});
}
function checkDetector(points,frame,hw){for(const p of points){point(p,hw);const row=frame.valid_row_intervals[Math.floor(p[1]+.5)];if(!row||p[0]<row[0]||p[0]>row[1])throw Error('确认心缘不能沿探测器黑边或未知视野边界');}}
function sampled(points){const result=[];for(let i=1;i<points.length;i++){const a=points[i-1],b=points[i],count=Math.max(1,Math.ceil(Math.hypot(b[0]-a[0],b[1]-a[1])));for(let j=0;j<=count;j++)result.push([a[0]+(b[0]-a[0])*j/count,a[1]+(b[1]-a[1])*j/count]);}return result;}
function validateObservation(o,m){
 const f=m.frames.find(x=>x.frame_index===o.frame_index);if(!Number.isInteger(o.frame_index)||!f||o.frame_sha256!==f.frame_sha256||o.timestamp_ms!==f.timestamp_ms)throw Error('帧号、时间或原始像素身份不匹配');
 if(!['visible_confirmed','uncertain','not_visible'].includes(o.review_state)||o.visible_heart_edge_confirmed!==(o.review_state==='visible_confirmed'))throw Error('请选择实际可见性并核对确认勾选');
 const confirmed=o.review_state==='visible_confirmed';if(!Array.isArray(o.arcs)||o.arcs.length>8||confirmed&&!o.arcs.length||o.review_state==='not_visible'&&o.arcs.length)throw Error('可见心缘须有描边；看不清时不能保留猜测心缘');
 for(const arc of o.arcs){if(!Array.isArray(arc.xy_px)||arc.xy_px.length<2||arc.xy_px.length>4096)throw Error('每段实际弧线至少两点');arc.xy_px.forEach(p=>point(p,m.image_hw));const samples=sampled(arc.xy_px);if(samples.length<2||!arc.xy_px.some(p=>Math.hypot(p[0]-arc.xy_px[0][0],p[1]-arc.xy_px[0][1])>=1))throw Error('弧段不能为零长度');if(arc.inward_side_point_xy_px!==null){point(arc.inward_side_point_xy_px,m.image_hw);inwardNormals(arc.xy_px,arc.inward_side_point_xy_px);}if(confirmed){if(arc.inward_side_point_xy_px===null)throw Error('每段可见心缘需要指定心内侧一点');checkDetector(samples,f,m.image_hw);checkDetector([arc.inward_side_point_xy_px],f,m.image_hw);}}
 if(!Array.isArray(o.excluded_polygons_xy_px)||o.excluded_polygons_xy_px.length>16)throw Error('排除区无效');for(const polygon of o.excluded_polygons_xy_px){if(!Array.isArray(polygon)||polygon.length<3||polygon.length>256)throw Error('排除区至少三个点');polygon.forEach(p=>point(p,m.image_hw));}if(typeof o.note!=='string')throw Error('备注必须是文字');
}
function buildReview(m,reviewer,observations){
 if(typeof reviewer!=='string'||!reviewer.trim())throw Error('请填写复核人或研究代号');if(!Array.isArray(observations)||!observations.length||observations.length>m.frames.length)throw Error('请至少保存一帧意见；可记录看不清或不确定');const seen=new Set();for(const o of observations){validateObservation(o,m);if(seen.has(o.frame_index))throw Error('帧号重复');seen.add(o.frame_index);}
 return {schema:'human_visible_heart_edges_v1',case_id:m.case_id,run_id:m.run_id,reviewer:reviewer.trim(),display_material_sha256:m.display_material_sha256,selection_sha256:m.selection_sha256,selected_camera_sha256:m.selected_camera_sha256,coordinate_convention:coordinates,suggestion_assisted:true,independent_blinded_truth:false,automatic_edges_used_as_truth:false,anatomical_identity_verified:false,absolute_geometry_accepted:false,clinical_validation:false,real_patient_mesh_fit_executed:false,heart_motion_reconstructed:false,patient_true_3d_tre_mm:null,observations:copy(observations)};
}
function validateReview(document,m){
 for(const key of ['case_id','run_id','display_material_sha256','selection_sha256','selected_camera_sha256'])if(document[key]!==m[key])throw Error('续审JSON与当前病例、材料或选定相机不匹配');
 if(document.schema!=='human_visible_heart_edges_v1'||document.coordinate_convention!==coordinates||document.suggestion_assisted!==true||document.patient_true_3d_tre_mm!==null||falseFlags.some(k=>document[k]!==false))throw Error('续审文件不能声明动态重建或临床验收');
 return buildReview(m,document.reviewer,document.observations);
}
function createEditor(m){
 let current=0,generation=0,loaded=null,playing=false,dirty=false,arcs=[],excluded=[],pending=[],selectedArc=0;const records=new Map();
 function ensure(){if(loaded!==current)throw Error('图像尚未完成加载，禁止在旧画面落笔');if(playing)throw Error('请暂停播放后标注');}
 function restore(){const saved=records.get(current);arcs=copy(saved?.arcs||[]);excluded=copy(saved?.excluded_polygons_xy_px||[]);pending=[];selectedArc=Math.max(0,arcs.length-1);dirty=false;}
 function mark(){ensure();dirty=true;}
 return {
  get currentFrame(){return current;},get loadedFrame(){return loaded;},get dirty(){return dirty;},get playing(){return playing;},
  get observations(){return copy([...records.values()].sort((a,b)=>a.frame_index-b.frame_index));},
  get draft(){return {arcs:copy(arcs),excluded_polygons_xy_px:copy(excluded),pending_polygon:copy(pending),selected_arc:selectedArc};},
  get savedCurrent(){return copy(records.get(current)||null);},
  requestFrame(index){if(dirty)throw Error('当前有未保存草稿，请保存或放弃后再切帧');if(!m.frames.some(f=>f.frame_index===index))throw Error('未知帧');current=index;loaded=null;generation++;restore();return {token:generation,frame_index:index};},
  acceptFrame(token,index){if(token!==generation||index!==current)return false;loaded=index;return true;},
  failFrame(token){if(token===generation)loaded=null;},
  addPoint(p){mark();point(p,m.image_hw);if(!arcs.length){arcs.push({xy_px:[],inward_side_point_xy_px:null});selectedArc=0;}const a=arcs[selectedArc];if(a.xy_px.length&&Math.hypot(p[0]-a.xy_px.at(-1)[0],p[1]-a.xy_px.at(-1)[1])<1e-6)return;a.xy_px.push(copy(p));},
  setSide(p){ensure();point(p,m.image_hw);if(!arcs.length||arcs[selectedArc].xy_px.length<2)throw Error('先描至少两点，再指定此段心内侧');inwardNormals(arcs[selectedArc].xy_px,p);mark();arcs[selectedArc].inward_side_point_xy_px=copy(p);},
  newArc(){ensure();if(arcs.length&&arcs[selectedArc].xy_px.length<2)throw Error('当前弧段至少两点，或先撤销/清空');if(arcs.length>=8)throw Error('每帧最多8段');mark();arcs.push({xy_px:[],inward_side_point_xy_px:null});selectedArc=arcs.length-1;},
  selectArc(index){ensure();if(!Number.isInteger(index)||index<0||index>=arcs.length)throw Error('未知弧段');selectedArc=index;},
  addExclusionPoint(p){mark();point(p,m.image_hw);pending.push(copy(p));},
  finishExclusion(){ensure();if(pending.length<3)throw Error('排除区至少三个点');if(excluded.length>=16)throw Error('最多16个排除区');mark();excluded.push(copy(pending));pending=[];},
  undo(mode='arc'){ensure();if(mode==='exclude'&&pending.length){mark();pending.pop();return;}if(arcs.length&&arcs[selectedArc].xy_px.length){mark();arcs[selectedArc].xy_px.pop();arcs[selectedArc].inward_side_point_xy_px=null;}},
  clear(){mark();arcs=[];excluded=[];pending=[];selectedArc=0;},touch:mark,
  discard(){ensure();restore();},
  setPlaying(value){if(value&&dirty)throw Error('草稿未保存，不能播放');playing=!!value;},
  save(state,note,confirmed){ensure();if(pending.length)throw Error('请先完成或撤销排除区');const f=m.frames.find(x=>x.frame_index===current),actual=arcs.filter(a=>a.xy_px.length);const o={frame_index:current,timestamp_ms:f.timestamp_ms,frame_sha256:f.frame_sha256,review_state:state,visible_heart_edge_confirmed:confirmed,arcs:copy(actual),excluded_polygons_xy_px:copy(excluded),note};validateObservation(o,m);records.set(current,copy(o));restore();return copy(o);},
  exportReview(reviewer){if(dirty)throw Error('请先保存当前帧草稿');if(playing)throw Error('请先暂停');return buildReview(m,reviewer,this.observations);},
  importReview(document){if(dirty||records.size)throw Error('请先导出当前记录；续审仅在空白页面导入，避免覆盖');const result=validateReview(document,m);for(const o of result.observations)records.set(o.frame_index,copy(o));restore();return result;}
 };
}
return {coordinates,canvasPoint:shared.canvasPoint,createExportGuard:shared.createExportGuard,inwardNormals,validateObservation,validateReview,buildReview,createEditor};
});
