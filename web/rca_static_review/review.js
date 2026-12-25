'use strict';
const Review = (() => {
  const kinds=['branches','pair','bone'], counts={branches:2,pair:4,bone:6};
  const blank = k=>({decision:'pending',points:k==='branches'?[[null,null],[null,null],[null,null]]:Array(k==='bone'?3:2).fill(null)});
  const create = frames=>({schema:'rca-static-review-v1',groups:Object.fromEntries(['A','B'].map(g=>[g,{
    views:frames[g].map(v=>({series:v.series,frame:v.frame})),
    branches:Array.from({length:2},()=>blank('branches')),bone:Array.from({length:6},()=>blank('bone')),
    pair:Array.from({length:3},()=>Array.from({length:4},()=>blank('pair')))
  }]))});
  const items=(d,g,k,s)=>k==='pair'?d.groups[g].pair[s]:d.groups[g][k];
  const flat=(r,k)=>k==='branches'?r.points.flat():r.points;
  const state=(r,k)=>r.decision==='same'?'same':r.decision!=='pending'?'skipped':flat(r,k).some(Boolean)?'draft':'blank';
  const distance=(a,b)=>240*Math.hypot(a[0]-b[0],a[1]-b[1]);
  function problem(rows,k,j){
    const r=rows[j];
    if(!flat(r,k).every(Boolean))return '请先补齐本项的点，或选择看不清。';
    if(k==='branches'){
      if(r.points.some(v=>distance(v[0],v[1])<5))return '方向点离根部太近，请沿侧支再向外点一些。';
    }else if(rows.some((v,i)=>i!==j&&v.decision==='same'&&v.points.some((p,l)=>distance(p,r.points[l])<4))){
      return '与已确认骨点过近，请换一个分散的标志。';
    }
    return '';
  }
  function all(d){
    const arr=[];
    for(const g of ['A','B'])for(const k of kinds)for(const s of k==='pair'?[1,0,2]:[0])
      items(d,g,k,s).forEach((r,i)=>arr.push({g,k,s,i,r,state:state(r,k)}));
    return arr;
  }
  function validate(raw,frames){
    const safe=create(frames);
    function assert(v){if(!v)throw new Error('Invalid review');}
    function shape(x,y){assert(x&&typeof x==='object'&&!Array.isArray(x)&&
        Object.keys(x).sort().join('|')===Object.keys(y).sort().join('|'));}
    shape(raw,safe);assert(raw.schema===safe.schema);shape(raw.groups,safe.groups);
    for(const g of ['A','B']){
      const a=raw.groups[g],b=safe.groups[g];shape(a,b);assert(Array.isArray(a.views)&&a.views.length===3);
      b.views.forEach((v,j)=>{shape(a.views[j],v);assert(v.frame===a.views[j].frame&&v.series===a.views[j].series)});
      assert(Array.isArray(a.pair)&&a.pair.length===3);
      for(const k of kinds)for(const s of k==='pair'?[0,1,2]:[0]){
        const source=items(raw,g,k,s),dest=items(safe,g,k,s);
        assert(Array.isArray(source)&&source.length===counts[k]);
        source.forEach((r,j)=>{
          shape(r,dest[j]);assert(['pending','same','different','unclear'].includes(r.decision));
          assert(Array.isArray(r.points)&&r.points.length===dest[j].points.length);
          if(k==='branches')assert(r.points.every(t=>Array.isArray(t)&&t.length===2));
          for(const p of flat(r,k))assert(p===null||(Array.isArray(p)&&p.length===2&&p.every(x=>Number.isFinite(x)&&x>=0&&x<=1)));
          dest[j]={decision:r.decision,points:structuredClone(r.points)};
        });
        dest.forEach((r,j)=>{if(r.decision==='same')assert(!problem(dest,k,j))});
      }
    }
    return safe;
  }
  return {create,items,flat,state,all,validate,problem,kinds,counts};
})();
if(typeof module!=='undefined')module.exports=Review;
