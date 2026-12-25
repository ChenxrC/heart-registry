// Offline viewer for a synthetic moving centreline tree, in Cartesian mm.
// The same camera and screen scale serve every frame, algorithm and truth overlay.
(() => {
  'use strict';

  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
  const cross = (a, b) => [
    a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]
  ];
  const unit = a => {
    const s = Math.hypot(...a) || 1;
    return [a[0]/s, a[1]/s, a[2]/s];
  };
  const basis = (yaw, pitch) => {
    const u = [Math.cos(yaw), 0, -Math.sin(yaw)];
    const d = [Math.sin(yaw)*Math.cos(pitch), Math.sin(pitch), Math.cos(yaw)*Math.cos(pitch)];
    return [u, cross(d, u), d];
  };
  const initial = { yaw: .34, pitch: .23, zoom: 1 };

  // Interpolate only along connected points of a single branch for smooth tubes.
  // Every input vertex is retained. This function never changes a temporal sample.
  function smooth(path, points, radius) {
    const curve = [];
    for (let j=0; j<path.length; j++) {
      const i = path[j];
      const x = points[i];
      curve.push([x[0], x[1], x[2], radius[i]]);
      if (j+1 === path.length) break;
      const k = path[j+1], y = points[k];
      const l = points[path[Math.max(0,j-1)]], r = points[path[Math.min(path.length-1,j+2)]];
      curve.push([
        (9*(x[0]+y[0])-l[0]-r[0])/16,
        (9*(x[1]+y[1])-l[1]-r[1])/16,
        (9*(x[2]+y[2])-l[2]-r[2])/16,
        .5*(radius[i]+radius[k])
      ]);
    }
    return curve;
  }

  function bounds(data) {
    const axes = basis(initial.yaw, initial.pitch);
    const lo = [Infinity, Infinity, Infinity], hi = lo.map(v => -v);
    let floor = Infinity;
    for (const series of Object.values(data.seq)) {
      if (series.length !== data.seq.truth.length) throw Error('Motion frame counts disagree');
      for (const frame of series) {
        if (frame.length !== data.radius.length) throw Error('Motion point counts disagree');
        frame.forEach((p,i) => {
          const r = data.radius[i];
          if (!(r>0) || !Number.isFinite(p[0]+p[1]+p[2]+r)) throw Error('Invalid tree geometry');
          axes.forEach((axis,k) => {
            const q = dot(p, axis);
            lo[k] = Math.min(lo[k], q-r);
            hi[k] = Math.max(hi[k], q+r);
          });
          floor = Math.min(floor, p[1]-r);
        });
      }
    }
    const mid = lo.map((v,i) => (v+hi[i])/2);
    const center = [0,1,2].map(i => axes.reduce((a,e,k) => a+mid[k]*e[i],0));
    const span = sub(hi,lo);
    const size = Math.max(...span);
    return { center, floor: floor - .04*size, size, span };
  }

  let modules;
  function loadThree() {
    if (modules) return modules;
    modules = (async () => {
      const code = key => new TextDecoder().decode(Uint8Array.from(atob(window.LOCAL_3D[key]), c => c.charCodeAt(0)));
      const urls = [];
      function blob(s) {
        const url = URL.createObjectURL(new Blob([s], { type:'text/javascript' }));
        urls.push(url);
        return url;
      }
      try {
        const core = blob(code('core'));
        const three = blob(code('three').replaceAll('./three.core.min.js',core));
        const controls = blob(code('controls').replaceAll("'three'", "'"+three+"'"));
        const [T, {OrbitControls}] = await Promise.all([import(three), import(controls)]);
        return { T, OrbitControls };
      } finally {
        urls.forEach(url => URL.revokeObjectURL(url));
      }
    })();
    return modules;
  }

  function tube(T, scene, material, cap, n) {
    const sides = 20;
    const geom = new T.BufferGeometry();
    const position = new T.BufferAttribute(new Float32Array(n*sides*3), 3).setUsage(T.DynamicDrawUsage);
    const normal = new T.BufferAttribute(new Float32Array(n*sides*3), 3).setUsage(T.DynamicDrawUsage);
    geom.setAttribute('position', position);
    geom.setAttribute('normal', normal);
    const indices = [], ring = [];
    for (let j=0; j<sides; j++) {
      const theta = 2*Math.PI*j/sides;
      ring.push([Math.cos(theta),Math.sin(theta)]);
      for (let i=0; i<n-1; i++) {
        const a = i*sides+j, b = i*sides+(j+1)%sides;
        indices.push(a,b,a+sides,b,b+sides,a+sides);
      }
    }
    geom.setIndex(indices);
    const mesh = new T.Mesh(geom,material);
    mesh.frustumCulled = false;
    const ends = [new T.Mesh(cap,material),new T.Mesh(cap,material)];
    scene.add(mesh,...ends);
    function update(curve) {
      // Parallel transport of the normal plane suppresses flips around inflection points.
      let a = [0,0,1];
      for (let i=0; i<n; i++) {
        const p = curve[i], left=curve[Math.max(0,i-1)], right=curve[Math.min(n-1,i+1)];
        const delta = sub(right,left);
        const tangent = unit(Math.hypot(...delta)>1e-8 ? delta : [0,1,0]);
        if (Math.abs(dot(tangent,a)) > .98) a = Math.abs(tangent[0]) < .7 ? [1,0,0] : [0,1,0];
        const b = unit(cross(tangent,a));
        a = cross(b,tangent);
        const slope = (right[3]-left[3])/Math.max(.001,Math.hypot(...delta));
        const norm = Math.hypot(1,slope);
        for (let j=0; j<sides; j++) {
          const [c,s] = ring[j], k=i*sides+j;
          const x = a[0]*c+b[0]*s, y = a[1]*c+b[1]*s, z = a[2]*c+b[2]*s;
          position.setXYZ(k,p[0]+x*p[3],p[1]+y*p[3],p[2]+z*p[3]);
          normal.setXYZ(k,(x-slope*tangent[0])/norm,(y-slope*tangent[1])/norm,(z-slope*tangent[2])/norm);
        }
      }
      [curve[0],curve[n-1]].forEach((p,i) => {
        ends[i].position.set(p[0],p[1],p[2]);
        ends[i].scale.setScalar(p[3]);
      });
      position.needsUpdate = normal.needsUpdate = true;
    }
    return { update, dispose: () => geom.dispose() };
  }

  function hardware({T,OrbitControls}, canvas, gl, paths, box, state, changed) {
    const renderer = new T.WebGLRenderer({
      canvas, context: gl, alpha: true, antialias: true, preserveDrawingBuffer: true
    });
    renderer.setClearColor(0,0);
    renderer.outputColorSpace = T.SRGBColorSpace;
    const camera = new T.OrthographicCamera(-1,1,1,-1,.01,box.size*12);
    const scene = new T.Scene();
    const controls = new OrbitControls(camera,canvas);
    controls.enablePan = false;
    controls.minZoom = .55;
    controls.maxZoom = 6;
    controls.minPolarAngle = .04;
    controls.maxPolarAngle = Math.PI-.04;
    controls.rotateSpeed = .58;
    controls.target.set(...box.center);
    function setPose() {
      const d=basis(state.yaw,state.pitch)[2];
      camera.position.set(...box.center.map((p,i) => p + 4*box.size*d[i]));
      camera.zoom=state.zoom;
      controls.update();
    }
    setPose();
    function rotate() {
      const z = sub(camera.position.toArray(),box.center);
      state.yaw = Math.atan2(z[0],z[2]);
      state.pitch = Math.atan2(z[1],Math.hypot(z[0],z[2]));
      state.zoom = camera.zoom;
      changed();
    }
    controls.addEventListener('change',rotate);
    scene.add(camera,new T.HemisphereLight(0xfff8eb,0x807186,1.08));
    function lamp(color,power,x,y,z) {
      const light = new T.DirectionalLight(color,power);
      light.position.set(x,y,z);
      camera.add(light,light.target);
    }
    lamp(0xfff6ed,2.25,-4,6,5);
    lamp(0xffc891,.66,4,-3,2);
    lamp(0xc0e5ff,2.1,2,4,-4);
    const material = new T.MeshPhongMaterial({
      color: 0xffc253, shininess: 38, specular: 0x594429, emissive: 0x472100
    });
    const cap = new T.SphereGeometry(1,20,12);
    const tubes = paths.map(path => tube(T,scene,material,cap,2*path.length-1));
    let previous;
    return {
      render(view, curves) {
        const { w,h,half,dpr }=view;
        const width=Math.round(w*dpr), height=Math.round(h*dpr);
        if (canvas.width!==width || canvas.height!==height) renderer.setSize(width,height,false);
        camera.top=half; camera.bottom=-half; camera.left=-half*w/h; camera.right=half*w/h;
        camera.updateProjectionMatrix();
        if (curves!==previous) tubes.forEach((tube,i)=>tube.update(curves[i]));
        previous=curves;
        renderer.render(scene,camera);
      },
      setPose,
      dispose() {
        controls.removeEventListener('change',rotate);
        controls.dispose();
        tubes.forEach(t=>t.dispose());
        cap.dispose(); material.dispose(); renderer.dispose();
      }
    };
  }

  // Software fallback: orthographic projection of tapered capsules, with a
  // per-pixel depth test so crossings remain correct as the view is rotated.
  function software(canvas) {
    const ctx=canvas.getContext('2d');
    let buffer, depth;
    return (view,curves) => {
      const { w,h,dpr,project,scale }=view;
      const ratio=Math.min(Math.max(1.6,dpr),1280/Math.max(w,h));
      const W=Math.round(w*ratio), H=Math.round(h*ratio);
      if (!buffer || buffer.width!==W || buffer.height!==H) {
        canvas.width=W; canvas.height=H;
        buffer=ctx.createImageData(W,H);
        depth=new Float32Array(W*H);
      }
      const pixels=buffer.data;
      pixels.fill(0);
      depth.fill(-Infinity);
      for (const curve of curves) {
        const points=curve.map(p=>project(p).map(x=>x*ratio).concat(p[3]*scale*ratio));
        for (let j=1;j<points.length;j++) {
          const [x,y,z,r]=points[j-1], [X,Y,Z,R]=points[j];
          const dx=X-x, dy=Y-y, dz=Z-z, dr=R-r;
          const ds=Math.max(dx*dx+dy*dy,.00001);
          const support=ds-dr*dr;
          const tangentSlope=dz/Math.sqrt(Math.max(1e-8,support+dz*dz));
          const xmax=Math.min(W-1,Math.ceil(Math.max(x+r,X+R)));
          const ymax=Math.min(H-1,Math.ceil(Math.max(y+r,Y+R)));
          const xmin=Math.max(0,Math.floor(Math.min(x-r,X-R)));
          const ymin=Math.max(0,Math.floor(Math.min(y-r,Y-R)));
          for (let sy=ymin;sy<=ymax;sy++) for (let sx=xmin;sx<=xmax;sx++) {
            const px=sx+.5-x, py=sy+.5-y;
            const B=px*dx+py*dy+r*dr, C=r*r-px*px-py*py;
            const u0=support>1e-8 ? clamp(B/support,0,1) : 2*B>support ? 1 : 0;
            const r0=r+dr*u0;
            const alpha=clamp(r0+.5-Math.sqrt(Math.max(0,r0*r0-(C+u0*(2*B-support*u0)))),0,1);
            if (!alpha) continue;
            // The frontmost sphere along a tilted segment is generally
            // displaced from its 2-D closest point. Solve for its contact.
            const u=support>1e-8 ?
              clamp((B+tangentSlope*Math.sqrt(Math.max(0,B*B+support*C)))/support,0,1) :
              C<0 || (C+2*B>=support && dz+Math.sqrt(C+2*B-support)>Math.sqrt(C)) ? 1 : 0;
            const rad=r+dr*u, a=px-u*dx, b=py-u*dy;
            const disc=C+u*(2*B-support*u), front=Math.sqrt(Math.max(0,disc));
            const d=z+u*dz+front, k=sy*W+sx;
            // A partly covered fringe must not win the depth test over a
            // true ray hit on the adjacent segment of the same thin branch.
            if (disc<0) {
              if (depth[k]!==-Infinity || pixels[4*k+3]>=alpha*255) continue;
            } else {
              if (d<=depth[k]) continue;
              depth[k]=d;
            }
            const diffuse=Math.max(0,(-.48*a-.68*b+.54*front)/rad);
            const spec=Math.max(0,(-.27*a-.39*b+.88*front)/rad)**28;
            const light=.53+.58*diffuse;
            pixels[4*k]=255*light+44*spec;
            pixels[4*k+1]=194*light+54*spec;
            pixels[4*k+2]=83*light+68*spec;
            pixels[4*k+3]=Math.max(pixels[4*k+3],alpha*255);
          }
        }
      }
      ctx.putImageData(buffer,0,0);
    };
  }

  function layer(host, name, input=false) {
    const canvas=document.createElement('canvas');
    canvas.dataset.layer=name;
    Object.assign(canvas.style,{
      position:'absolute',inset:'0',width:'100%',height:'100%',display:'block',
      pointerEvents:input?'auto':'none',touchAction:'none',cursor:input?'grab':'default'
    });
    if (!input) canvas.setAttribute('aria-hidden','true');
    host.append(canvas);
    return canvas;
  }

  function drawPlane(canvas,view,box) {
    const {w,h,dpr,project}=view;
    const W=Math.round(w*dpr), H=Math.round(h*dpr);
    if (canvas.width!==W || canvas.height!==H) {canvas.width=W;canvas.height=H}
    const ctx=canvas.getContext('2d');
    ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.clearRect(0,0,w,h);
    const [x,,z]=box.center, y=box.floor, step=box.size*.115;
    ctx.beginPath();
    for(let i=-5;i<=5;i++) {
      ctx.moveTo(...project([x+step*i,y,z-5*step]));
      ctx.lineTo(...project([x+step*i,y,z+5*step]));
      ctx.moveTo(...project([x-5*step,y,z+step*i]));
      ctx.lineTo(...project([x+5*step,y,z+step*i]));
    }
    ctx.lineWidth=1;
    ctx.strokeStyle='rgba(112,158,194,.22)';
    ctx.stroke();
  }

  function drawOverlay(canvas,view,truth) {
    const { w,h,dpr,project,axes:[u,v,d] }=view;
    const W=Math.round(w*dpr), H=Math.round(h*dpr);
    if (canvas.width!==W || canvas.height!==H) {canvas.width=W;canvas.height=H}
    const ctx=canvas.getContext('2d');
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
    ctx.lineCap=ctx.lineJoin='round';
    if (truth) {
      ctx.beginPath();
      for (const line of truth) {
        ctx.moveTo(...project(line[0]));
        for(let i=1;i<line.length;i++)ctx.lineTo(...project(line[i]));
      }
      const width=clamp(view.scale*.46,1.15,1.65);
      ctx.lineWidth=width+1;ctx.strokeStyle='rgba(5,27,39,.58)';ctx.stroke();
      ctx.lineWidth=width;ctx.strokeStyle='#53e7d1';ctx.stroke();
    }
    ctx.save();
    ctx.translate(40,h-36);
    ctx.font='600 11px "Segoe UI",sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
    for(const k of [0,1,2].sort((a,b)=>d[a]-d[b])) {
      const color=['#fea08e','#8cdbab','#96bfff'][k];
      const size=Math.hypot(u[k],v[k]);
      if(size<.12)continue;
      const x=u[k]*21,y=-v[k]*21;
      ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(x,y);ctx.lineWidth=1.6;
      ctx.strokeStyle=ctx.fillStyle=color;ctx.stroke();
      ctx.beginPath();ctx.arc(x,y,2,0,2*Math.PI);ctx.fill();
      ctx.fillText('XYZ'[k],x+u[k]*9/size,y-v[k]*9/size);
    }
    ctx.beginPath();ctx.arc(0,0,2.4,0,2*Math.PI);ctx.fillStyle='#e0edff';ctx.fill();
    ctx.restore();
  }

  window.initMotionScene = function initMotionScene(host,data) {
    if (!data.paths?.length || data.paths.some(p=>p.length<2 || p.some(i=>!(data.radius[i]>0)))) {
      throw Error('Invalid tree branches');
    }
    const box=bounds(data);
    const state={...initial};
    const grid=layer(host,'grid'),fallback=layer(host,'software',true);
    const canvas=layer(host,'webgl',true),overlay=layer(host,'truth');
    const fallbackDraw=software(fallback);
    let disposed=false, hardwareView=null, previousView='', curves, truth, show=true;
    canvas.style.display='none';
    host.dataset.engine='canvas';
    host.dataset.ready='false';

    function render() {
      if(disposed || !curves)return;
      const w=host.clientWidth, h=host.clientHeight;
      if(!w || !h)return;
      const dpr=Math.min(2,Math.max(1,devicePixelRatio||1));
      const half=.596*Math.max(box.span[0]*h/w,box.span[1]);
      const axes=basis(state.yaw,state.pitch),scale=state.zoom*h/(2*half);
      const project=p=>{
        const offset=sub(p,box.center);
        return [w/2+dot(axes[0],offset)*scale,h/2-dot(axes[1],offset)*scale,dot(axes[2],offset)*scale];
      };
      const view={w,h,dpr,half,axes,scale,project};
      const key=[w,h,dpr,state.yaw,state.pitch,state.zoom].join('/');
      if (key!==previousView) {drawPlane(grid,view,box);previousView=key}
      if (hardwareView)hardwareView.render(view,curves);
      else fallbackDraw(view,curves);
      drawOverlay(overlay,view,show?truth:null);
    }
    function update(i,method='joint',showTruth=true) {
      if (disposed)return;
      const series=data.seq[method];
      if (!Number.isInteger(i) || !series?.[i])throw Error('Unknown motion sample');
      const build=frame=>data.paths.map(path=>smooth(path,frame,data.radius));
      curves=build(series[i]);truth=build(data.seq.truth[i]);show=showTruth;
      host.dataset.frame=String(i);host.dataset.method=method;
      render();
    }
    function reset() {
      Object.assign(state,initial);
      hardwareView?.setPose();
      render();
    }
    function fallbackMode() {
      hardwareView?.dispose();
      hardwareView=null;
      canvas.style.display='none';fallback.style.display='block';
      host.dataset.engine='canvas';
      render();
    }
    const gesture=new Map();
    function gap() {
      const [a,b]=gesture.values();
      return Math.max(1,Math.hypot(a[0]-b[0],a[1]-b[1]));
    }
    fallback.onpointerdown=e=>{
      fallback.setPointerCapture(e.pointerId);
      gesture.set(e.pointerId,[e.clientX,e.clientY]);
    };
    fallback.onpointermove=e=>{
      if (!gesture.has(e.pointerId))return;
      const [x,y]=gesture.get(e.pointerId);
      const old=gesture.size===2 ? gap() : 0;
      gesture.set(e.pointerId,[e.clientX,e.clientY]);
      if (gesture.size===1) {
        state.yaw-=(e.clientX-x)*.009;
        state.pitch=clamp(state.pitch+(e.clientY-y)*.009,-1.53,1.53);
      } else if (gesture.size===2) state.zoom=clamp(state.zoom*gap()/old,.55,6);
      render();
    };
    fallback.onlostpointercapture=e=>gesture.delete(e.pointerId);
    fallback.addEventListener('wheel',e=>{
      e.preventDefault();state.zoom=clamp(state.zoom*Math.exp(-e.deltaY*.0012),.55,6);render();
    },{passive:false});
    canvas.addEventListener('webglcontextlost',()=>{if(!disposed)fallbackMode()});
    const observer=new ResizeObserver(render);
    observer.observe(host);
    update(0);
    const ready=(async()=>{
      try {
        const gl=window.LOCAL_3D && canvas.getContext('webgl2',{
          antialias:true,alpha:true,preserveDrawingBuffer:true
        });
        if (gl) {
          const libs=await loadThree();
          if(disposed)return;
          hardwareView=hardware(libs,canvas,gl,data.paths,box,state,render);
          canvas.style.display='block';fallback.style.display='none';
          host.dataset.engine='webgl';
          render();
        }
      } catch(error) {
        if(!disposed)fallbackMode();
        console.warn('3D display using Canvas',error.message);
      }
      if(!disposed)host.dataset.ready='true';
      return host.dataset.engine;
    })();
    function dispose() {
      disposed=true;observer.disconnect();
      hardwareView?.dispose();
      [grid,fallback,canvas,overlay].forEach(layer=>layer.remove());
      delete host.dataset.ready;delete host.dataset.engine;
      delete host.dataset.frame;delete host.dataset.method;
    }
    return { update, reset, dispose, ready, get engine(){return host.dataset.engine} };
  };
})();
