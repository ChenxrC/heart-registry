'use strict';
const test=require('node:test'),assert=require('node:assert/strict');
const api=()=>require('../../web/heart_mesh_motion/edge_review.js');
function material(){return {case_id:'1000001',run_id:'series_07',image_hw:[81,101],display_material_sha256:'a'.repeat(64),selection_sha256:'b'.repeat(64),selected_camera_sha256:'c'.repeat(64),frames:Array.from({length:7},(_,i)=>({frame_index:i,timestamp_ms:i*100,frame_sha256:String(i).repeat(64),valid_row_intervals:Array.from({length:81},()=>[4,96])}))};}
function ready(){const m=material(),e=api().createEditor(m),r=e.requestFrame(0);assert.equal(e.acceptFrame(r.token,0),true);return {m,e};}
function visible(e){e.addPoint([20,10]);e.addPoint([20,20]);e.setSide([30,15]);e.save('visible_confirmed','synthetic QA',true);}

test('native and crop coordinates share the existing integer-centre convention',()=>{
 const C=api();assert.deepEqual(C.canvasPoint([110,120],{left:10,top:20,width:202,height:162},{x:0,y:0,width:101,height:81},[81,101]),[49.5,49.5]);
 assert.deepEqual(C.canvasPoint([100,100],{left:0,top:0,width:200,height:200},{x:30,y:40,width:20,height:20},[81,101]),[39.5,49.5]);
});
test('side point sets the same inward normal under reversed tracing',()=>{
 assert.deepEqual(api().inwardNormals([[20,10],[20,20]],[30,15]),[[1,0]]);
 assert.deepEqual(api().inwardNormals([[20,20],[20,10]],[30,15]),[[1,0]]);
 assert.throws(()=>api().inwardNormals([[20,10],[20,20]],[20,15]));
});
test('stale image completion never enables drawing on the wrong frame',()=>{
 const e=api().createEditor(material()),old=e.requestFrame(0),next=e.requestFrame(1);
 assert.equal(e.acceptFrame(old.token,0),false);assert.throws(()=>e.addPoint([20,10]));
 assert.equal(e.acceptFrame(next.token,1),true);e.addPoint([20,10]);assert.equal(e.currentFrame,1);
});
test('dirty draft blocks frame switch playback and review export',()=>{
 const {m,e}=ready();e.addPoint([20,10]);assert.throws(()=>e.requestFrame(1));assert.throws(()=>e.setPlaying(true));assert.throws(()=>e.exportReview('reader'));
 e.discard();assert.equal(e.dirty,false);assert.equal(e.observations.length,0);
});
test('visible arcs require separate confirmation and an actual inward-side point',()=>{
 const {e}=ready();e.addPoint([20,10]);e.addPoint([20,20]);assert.throws(()=>e.save('visible_confirmed','',true));
 e.setSide([30,15]);assert.throws(()=>e.save('visible_confirmed','',false));e.save('visible_confirmed','',true);
 assert.equal(e.observations.length,1);assert.equal(e.observations[0].arcs.length,1);
});
test('disjoint arcs and explicit exclusions are not closed heart foreground',()=>{
 const {e}=ready();e.addPoint([20,10]);e.addPoint([20,20]);e.setSide([30,15]);e.newArc();
 e.addPoint([50,40]);e.addPoint([60,40]);e.setSide([55,50]);e.addExclusionPoint([70,50]);e.addExclusionPoint([80,50]);
 assert.throws(()=>e.save('visible_confirmed','',true));e.addExclusionPoint([80,60]);e.finishExclusion();e.save('visible_confirmed','',true);
 assert.equal(e.observations[0].arcs.length,2);assert.equal(e.observations[0].arcs[0].xy_px.length,2);assert.equal(e.observations[0].excluded_polygons_xy_px.length,1);
});
test('playback prevents edits even while a complete frame is displayed',()=>{
 const {e}=ready();e.setPlaying(true);assert.throws(()=>e.addPoint([20,10]));assert.throws(()=>e.save('not_visible','',false));e.setPlaying(false);e.save('not_visible','',false);
 assert.equal(e.observations[0].arcs.length,0);
});
test('unreviewed frames stay absent; missing frames never gain model-derived arcs',()=>{
 const {e}=ready();e.save('not_visible','cannot see',false);const value=e.exportReview('reader');
 assert.equal(value.observations.length,1);assert.equal(value.heart_motion_reconstructed,false);assert.equal(value.absolute_geometry_accepted,false);assert.equal(value.observations[0].arcs.length,0);
});
test('resume validates camera frame bytes time and does not overwrite unsaved data',()=>{
 const {e,m}=ready();visible(e);const value=e.exportReview('reader'),next=api().createEditor(m);next.importReview(value);
 assert.equal(next.observations.length,1);assert.throws(()=>next.importReview(value));
 const bad=JSON.parse(JSON.stringify(value));bad.observations[0].timestamp_ms=999;
 assert.throws(()=>api().createEditor(m).importReview(bad));bad.observations[0].timestamp_ms=0;bad.selected_camera_sha256='d'.repeat(64);
 assert.throws(()=>api().createEditor(m).importReview(bad));
});
test('saved changes need actual download acknowledgment and a new name invalidates it',()=>{
 const guard=api().createExportGuard();guard.changed();guard.requested('reader');assert.equal(guard.needsWarning(false,'reader',true),true);
 guard.acknowledge('reader');assert.equal(guard.needsWarning(false,'reader',true),false);assert.equal(guard.needsWarning(false,'other',true),true);
 guard.changed();assert.equal(guard.needsWarning(false,'reader',true),true);
});
