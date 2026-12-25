"""Local in-memory analysis of one consented right coronary cardiac window."""
import numpy as np
from PIL import Image, ImageDraw


def gray(a, lo=-115, hi=610):
    return ((a.astype(np.float32)-lo)*(255/(hi-lo))).clip(0,255).astype(np.uint8)


def tile_sheet(tiles, cols, size, file):
    out = Image.new("RGB", (cols*(size+2), ((len(tiles)+cols-1)//cols)*(size+22)), "#102131")
    draw = ImageDraw.Draw(out)
    for i,(label,arr) in enumerate(tiles):
        x,y = (i%cols)*(size+2), (i//cols)*(size+22)
        im = Image.fromarray(arr)
        im.thumbnail((size,size),Image.Resampling.LANCZOS)
        out.paste(im,(x+(size-im.width)//2,y+(size-im.height)//2))
        draw.text((x+5,y+size+2),label,fill="#bfe8ed")
    out.save(file)


def overview(s):
    vol=s["vol"][74]
    tiles=[("74%   slab "+str(i+1),gray(a.max(axis=0))) for i,a in enumerate(np.array_split(vol,16))]
    tile_sheet(tiles,4,186,s["out"]/"reference.png")
    print("Three phase spacing",s["pitch"])


def local(s):
    ct=s["vol"][74]
    tiles=[]
    for z in range(140,27,-7):
        crop=ct[z-3:z+4,60:260,84:284]
        m=gray(crop.max(axis=0),-60,900)
        # Scale along the edges to guide centre selection on the cropped grid.
        m[0:4,::20]=255
        m[::20,0:4]=255
        tiles.append((f"slab {len(tiles)+1}",m))
    tile_sheet(tiles,4,200,s["out"]/"local.png")


def probe(s):
    import getpass
    import rca_tube_probe as tube
    import importlib
    importlib.reload(tube)
    text=getpass.getpass("Enter local image hints (slab,col,row), transient only: ")
    hints=np.array([list(map(float,q.split(','))) for q in text.split()])
    hints=np.column_stack((140-(hints[:,0]-1)*7,hints[:,2]+60,hints[:,1]+84))*s["pitch"]
    vol=s["vol"][74]
    path=tube.ridge_path(vol,s["pitch"],hints)
    path=tube.recenter(vol,s["pitch"],path)
    s["line"]={74:path}
    s["hints"]=hints
    img=tube.sections(vol,path,s["pitch"])
    stats=tube.diagnostics(vol,path,s["pitch"])
    print(stats,flush=True)
    print("HU run",img[:,46:50,46:50].mean((1,2)).astype(int)[::5],flush=True)
    if s.get("diagnostic_sheets", True):
        tile_sheet([(f"{i+1}",gray(img[i],-100,720)) for i in np.linspace(0,len(path)-1,18).astype(int)],6,96,s["out"]/"cross.png")


def sam(s):
    import rca_tube_probe as tube
    if "net" not in s:
        s["net"]=tube.tracker()
    seq=tube.sections(s["vol"][74],s["line"][74],s["pitch"])
    mask,keys=tube.sam_masks(s["net"],seq,gray)
    s["sam"]={74:(mask,keys)}
    overlap(s,74)


def overlap(s,ph):
    import rca_tube_probe as tube
    a,k=s["sam"][ph]
    seq=tube.sections(s["vol"][ph],s["line"][ph],s["pitch"])
    b=np.array([tube.shape_mask(im) for im in seq])
    cnt=a.sum((1,2))
    dice=2*(a&b).sum((1,2))/np.maximum(1,cnt+b.sum((1,2)))
    print(ph,len(a),len(k),"nonempty",sum(cnt>0),"areas",np.percentile(cnt,[10,50,90]),"agreement",np.percentile(dice,[10,50,90]))


def retry(s):
    import gc,torch
    gc.collect()
    torch.cuda.empty_cache()
    print("GPU free",torch.cuda.mem_get_info(),"allocated",torch.cuda.memory_allocated(),flush=True)
    try:
        sam(s)
    except Exception as e:
        import traceback
        print(type(e).__name__,str(e)[:500],[(f.name,f.lineno) for f in traceback.extract_tb(e.__traceback__)])


def compact(s):
    import torch,gc,sys,os
    import rca_tube_probe as tube
    os.environ["HF_HUB_OFFLINE"]="1"
    sys.path.insert(0,str(tube.sam31_directory()))
    import engine
    sys.path[:0]=[str(engine.RUNTIME/"packages"),str(engine.RUNTIME/"upstream")]
    import sam3.model_builder as mb
    original=mb._create_vit_backbone
    def reduced(*args,**kwargs):
        prev=torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            return original(*args,**kwargs)
        finally:
            torch.set_default_dtype(prev)
    mb._create_vit_backbone=reduced
    try:
        retry(s)
    finally:
        mb._create_vit_backbone=original
        gc.collect()
        torch.cuda.empty_cache()


def motion(s):
    import rca_e_phase as me
    me.transport(s)


def propagate(s):
    import rca_tube_probe as tube
    import gc, torch
    torch.cuda.empty_cache()
    motion(s)
    for ph in (67,81):
        seq=tube.sections(s["vol"][ph],s["line"][ph],s["pitch"])
        s["sam"][ph]=tube.sam_masks(s["net"],seq,gray)
        overlap(s,ph)
    del s["net"]
    gc.collect()
    torch.cuda.empty_cache()
    print("Phase tracking complete",flush=True)


def review(s):
    import rca_tube_review as m
    m.summary(s,gray)


def fix(s):
    import rca_tube_review as m
    try:
        m.refresh(s,gray)
    finally:
        m.summary(s,gray)


def project(s):
    import importlib,rca_e_projection as projection,json
    importlib.reload(projection)
    data=projection.compare(s)
    s["summary"]["projection"]=data
    (s["out"]/"summary.json").write_text(json.dumps(s["summary"],allow_nan=False,indent=2),encoding="utf8")


def audit(s):
    import rca_e_arms as arms,importlib
    importlib.reload(arms)
    info,s["arms"]=arms.assess(s)
    s["summary"]["branches"]=info
    print("Side segments",info,flush=True)
    check(s)


def check(s):
    import rca_tube_probe as tube
    from PIL import Image
    arr=[]
    for ph in (67,74,81):
        seq=tube.sections(s["vol"][ph],s["line"][74],s["pitch"])
        arr.append(np.hstack([gray(seq[round((len(seq)-1)*r)],-120,780) for r in (.25,.5,.75)]))
    Image.fromarray(np.vstack(arr)).resize((240,240),Image.Resampling.LANCZOS).save(s["out"]/"fixed.png")
    project(s)


def process(s,cmd):
    {"overview":overview,"local":local,"probe":probe,"sam":sam,"retry":retry,"compact":compact,"motion":motion,"propagate":propagate,"review":review,"fix":fix,"project":project,"audit":audit,"check":check}[cmd](s)
