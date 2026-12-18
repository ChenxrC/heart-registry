(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.S7ReviewCore=api;})(globalThis,function(){
'use strict';
const coordinates='0-based native pixel centers; x=column/right, y=row/down';
function canvasPoint(client,rect,view,hw){
 const values=[...client,rect.left,rect.top,rect.width,rect.height,view.x,view.y,view.width,view.height,...hw];
 if(!values.every(Number.isFinite)||rect.width<=0||rect.height<=0||view.width<=0||view.height<=0)throw Error('无效显示坐标');
 return [Math.max(0,Math.min(hw[1]-1,view.x+(client[0]-rect.left)*view.width/rect.width-.5)),Math.max(0,Math.min(hw[0]-1,view.y+(client[1]-rect.top)*view.height/rect.height-.5))];
}
function validateObservations(observations,m){
 if(!Array.isArray(observations)||observations.length<1||observations.length>m.region_ids.length)throw Error('请至少保存一项真实复核意见，可选不确定或看不清');
 const seen=new Set(),named=[];
 for(const o of observations){
  if(!m.region_ids.includes(o.source_region_id)||seen.has(o.source_region_id))throw Error('区域重复或未知');seen.add(o.source_region_id);
  if(!['same_region_visible','identity_uncertain','not_visible'].includes(o.review_state))throw Error('请选择复核状态');
  if(o.same_region_confirmed_by_reviewer!==(o.review_state==='same_region_visible'))throw Error('同一块椎体确认与复核状态不符');
  const arcs=o.target_arcs_xy_px;if(!Array.isArray(arcs)||arcs.length>8)throw Error('每区域最多8段开放弧线');
  if(o.review_state==='same_region_visible'&&!arcs.length)throw Error('请在S7原图描至少一段可见骨缘');
  if(o.review_state==='not_visible'&&arcs.length)throw Error('看不清时不能保留推测骨缘；请清除或改为对应不确定');
  for(const arc of arcs){
   if(!Array.isArray(arc)||arc.length<2||arc.length>4096)throw Error('每段弧线至少两点');let length=0;
   arc.forEach((p,i)=>{if(!Array.isArray(p)||p.length!==2||!p.every(Number.isFinite)||p[0]<0||p[1]<0||p[0]>m.target.image_hw[1]-1||p[1]>m.target.image_hw[0]-1)throw Error('骨缘点必须是图内原生像素');if(i)length+=Math.hypot(p[0]-arc[i-1][0],p[1]-arc[i-1][1]);});
   if(length<1)throw Error('每段弧长至少1个原生像素');
  }
  if(o.anatomical_level===null){if(o.level_confirmed_by_reviewer!==false)throw Error('未知编号不能标为已确认');}
  else{if(o.review_state!=='same_region_visible'||!m.ct_levels.includes(o.anatomical_level)||o.level_confirmed_by_reviewer!==true||typeof o.level_basis!=='string'||!o.level_basis.trim())throw Error('填写编号时须确认同名、勾选编号核查并写明依据；否则请保留未知');named.push([m.region_ids.indexOf(o.source_region_id),m.ct_levels.indexOf(o.anatomical_level)]);}
 }
 named.sort((a,b)=>a[0]-b[0]);for(let i=1;i<named.length;i++)if(named[i][1]<=named[i-1][1])throw Error('编号与R1/R2/R3上下顺序有冲突；请复核或保留未知');
}
function buildReview(m,reviewer,observations){
 if(typeof reviewer!=='string'||!reviewer.trim())throw Error('请填写复核人或研究代号');validateObservations(observations,m);
 const result={schema:'human_s7_bone_correspondence_edges_v1',case_id:m.case_id,display_material_sha256:m.display_material_sha256,parent_local_material_sha256:m.parent_local_material_sha256,source_review_sha256:m.source_review_sha256,reviewer:reviewer.trim(),source_run:m.source.run_id,source_frame_index:m.source.frame_index,target_run:m.target.run_id,target_frame_index:m.target.frame_index,coordinate_convention:coordinates,suggestion_assisted:true,independent_blinded_truth:false,automatic_target_arcs_used:false,anatomical_identity_verified:false,absolute_geometry_accepted:false,clinical_validation:false,rigid_refit_allowed:false,rigid_refit_executed:false,heart_deformation_executed:false,patient_true_3d_tre_mm:null,observations:JSON.parse(JSON.stringify(observations))};
 return result;
}
function createExportGuard(){
 let revision=0,exportedRevision=0,exportedReviewer='',request=null;
 const name=value=>typeof value==='string'?value.trim():'';
 function canAcknowledge(draftDirty,reviewer){return !draftDirty&&request!==null&&request.revision===revision&&request.reviewer===name(reviewer)&&!!name(reviewer);}
 return {
  changed(){revision++;request=null;},
  requested(reviewer){if(!name(reviewer))throw Error('复核人不能为空');request={revision,reviewer:name(reviewer)};},
  canAcknowledge,
  acknowledge(reviewer,draftDirty=false){if(!canAcknowledge(draftDirty,reviewer))throw Error('当前内容已变化或尚未请求下载，请重新导出');exportedRevision=revision;exportedReviewer=name(reviewer);request=null;},
  needsWarning(draftDirty,reviewer,hasRecords){return !!draftDirty||!!hasRecords&&(revision!==exportedRevision||exportedReviewer!==name(reviewer));}
 };
}
return {canvasPoint,validateObservations,buildReview,createExportGuard};
});
