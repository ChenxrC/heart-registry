"""In-memory SAM 3.1 checks and limited, downsampled curved-plane comparisons."""
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
import rca_tube_probe as tube


def audit(seq, masks):
    ref=np.array([tube.shape_mask(img) for img in seq])
    count=masks.sum(axis=(1,2))
    same=2*(masks&ref).sum((1,2))/np.maximum(1,count+ref.sum((1,2)))
    hu=seq[:,46:50,46:50].mean((1,2))
    centered=masks[:,45:51,45:51].sum((1,2))>=16
    ok=(hu>=150)&centered&(same>=.55)&(count>=22)&(count<=700)
    return ok,same,ref


def refine(net,seq,original,gray):
    raw=original.copy()
    ok,dice,ref=audit(seq,raw)
    hint_count=0
    changes=0
    for idx in np.array_split(np.arange(len(seq)),int(np.ceil(len(seq)/12))):
        if ok[idx].all():
            continue
        support=ref[idx].sum((1,2))
        hu=seq[idx,46:50,46:50].mean((1,2))
        eligible=(support>=30)&(support<530)&(hu>=165)
        if not eligible.any():
            continue
        score=np.clip(hu,100,400)-8*np.abs(idx-np.mean(idx[~ok[idx]]))
        at=int(np.argmax(np.where(eligible,score,-np.inf)))
        seed=ref[idx[at]]
        y,x=np.nonzero(seed)
        box=[int(x.min()-1),int(y.min()-1),int(x.max()+2),int(y.max()+2)]
        py,px=np.unravel_index(np.argmax(ndi.distance_transform_edt(seed)),seed.shape)
        points=[[int(px),int(py),1]]
        for d in (0,np.pi/2,np.pi,3*np.pi/2):
            for t in range(6,27):
                xx=int(px+np.cos(d)*t)
                yy=int(py+np.sin(d)*t)
                if not seed[yy,xx]:
                    points.append([int(xx+np.cos(d)*3),int(yy+np.sin(d)*3),0])
                    break
        out=net.run(object(),np.ascontiguousarray(gray(seq[idx],-80,520)),at,box,points)
        net.feature_key=net.features=None
        new=np.array([out[i] for i in range(len(idx))])
        new_ok,_,_=audit(seq[idx],new)
        # A targeted retry is only retained when all support checks pass.
        # These tests then cannot be used as independent validation.
        replace=(~ok[idx])&new_ok
        raw[idx[replace]]=new[replace]
        changes+=int(replace.sum())
        hint_count+=1
    return raw,changes,hint_count


def render(s,ph,gray):
    seq=tube.sections(s["vol"][ph],s["line"][ph],s["pitch"])
    original,prompts=s["sam"][ph]
    masks,changed,extra=s.get("refined",{}).get(ph,(original,0,0))
    ok,dice,ref=audit(seq,masks)
    old,_,_=audit(seq,original)
    # Alternate grey CPR and masks on the same local moving planes.
    im=gray(seq[:,:,45:51].max(axis=2).T,-110,750)
    cut=masks[:,:,46:50].any(axis=2).T
    border=cut & ~ndi.binary_erosion(cut)
    raw=np.repeat(im[...,None],3,axis=2)
    show=raw.copy()
    show[border&ok[None,:]]=(37,238,187)
    show[border&~ok[None,:]]=(255,170,68)
    show[-4:]=np.where(ok[None,:,None],np.array([37,238,187]),np.array([255,170,68]))
    out=Image.new("RGB",(240,184),"#102131")
    for i,a in enumerate((raw,show)):
        out.paste(Image.fromarray(a).resize((240,86),Image.Resampling.BILINEAR),(0,92*i))
    out.save(s["out"]/f"segments_{ph}.png")
    raw_nonempty=original.sum((1,2))>0
    longest=max([b[0].stop-b[0].start for b in ndi.find_objects(ndi.label(ok)[0])]+[0])
    summary=dict(raw_nonempty=int(raw_nonempty.sum()),sections=len(seq),initial_prompts=len(prompts),
                 initial_supported=int(old.sum()),extra_prompts=extra,recovered=changed,
                 supported=int(ok.sum()),longest_run=int(longest),median_agreement=round(float(np.median(dice)),3))
    return summary,ok


def refresh(s,gray):
    import torch,gc
    import sam3.model_builder as mb
    orig=mb._create_vit_backbone
    def reduced(*args,**kwargs):
        before=torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            return orig(*args,**kwargs)
        finally:
            torch.set_default_dtype(before)
    gc.collect()
    torch.cuda.empty_cache()
    mb._create_vit_backbone=reduced
    try:
        model=tube.tracker()
    finally:
        mb._create_vit_backbone=orig
    s["refined"]={}
    for ph in (67,74,81):
        seq=tube.sections(s["vol"][ph],s["line"][ph],s["pitch"])
        s["refined"][ph]=refine(model,seq,s["sam"][ph][0],gray)
        print("Updated",ph,s["refined"][ph][1:],flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def summary(s,gray):
    import json
    import rca_e_phase
    result=dict(schema="rca-e-window-v1",seed_phase=74,pixel_mm=s["pitch"].round(6).tolist(),
                phase=s["phase"],track={},method="SAM 3.1 bfloat16 backbone + local review",
                confirmed_landmarks=False,patient_tre_mm=None,calibration_applied=False)
    s["accepted"]={}
    for ph in (67,74,81):
        row,ok=render(s,ph,gray)
        result["track"][ph]=dict(row, **rca_e_phase.metrics(s["vol"][ph],s["line"][ph],s["pitch"]))
        s["accepted"][ph]=ok
        print(ph,row,flush=True)
    s["summary"]=result
    (s["out"]/"summary.json").write_text(json.dumps(result,allow_nan=False,indent=2),encoding="utf8")
