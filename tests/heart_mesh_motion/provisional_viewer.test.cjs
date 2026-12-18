'use strict';
const test=require('node:test'),assert=require('node:assert/strict');
const api=()=>require('../../web/heart_mesh_motion/provisional_viewer.js');
test('viewer extracts the actual selected frame vertices without invented deformation',()=>{
 const a=Float32Array.from({length:27},(_,i)=>i+.25),m={frame_count:3,vertex_count:3,models:{rigid_inplane:{available:true,vertices_f32:Buffer.from(a.buffer).toString('base64')}}};
 assert.deepEqual(Array.from(api().modelFrame(m,'rigid_inplane',1)),[9.25,10.25,11.25,12.25,13.25,14.25,15.25,16.25,17.25]);
 assert.throws(()=>api().modelFrame(m,'rigid_inplane',3));m.models.rigid_inplane.available=false;assert.throws(()=>api().modelFrame(m,'rigid_inplane',0));
});
test('playback follows native acquisition time and does not force uniform phase',()=>{
 assert.equal(api().frameAtTime([0,100,500],450),1);assert.equal(api().frameAtTime([0,100,500],600),2);
 assert.equal(api().frameAtTime([0,100,500],0),0);
});
test('stale image completion cannot change mesh/XA displayed frame identity',()=>{
 const g=api().createFrameGuard(),old=g.request('static',0),next=g.request('rigid_inplane',3);
 assert.equal(g.accept(old),false);assert.equal(g.accept(next),true);assert.deepEqual(g.shown,{model:'rigid_inplane',frame:3});
});
test('3D canvas cannot grow grid intrinsic width through ResizeObserver feedback',()=>{
 const html=require('node:fs').readFileSync(require('node:path').join(__dirname,'../../web/heart_mesh_motion/provisional_viewer.html'),'utf8');
 assert.match(html,/grid-template-columns:\s*minmax\(0,\s*1\.15fr\)\s+minmax\(0,\s*1fr\)/);
 assert.match(html,/\.panels\s*>\s*section\s*\{[^}]*min-width:\s*0/);
 assert.match(html,/#scene\s*>\s*canvas\s*\{[^}]*position:\s*absolute/);
 assert.match(html,/@media\s*\(max-width:900px\)\s*\{\s*\.panels\s*\{\s*grid-template-columns:\s*minmax\(0,1fr\)/);
});
