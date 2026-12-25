"""CTA phase transport near the probe. No deformations leave process memory."""
import numpy as np
from scipy import ndimage as ndi


def warp_probe(ref, mov, line, pitch):
    import SimpleITK as sitk
    lo=np.maximum(0,np.floor((line.min(0)-15)/pitch).astype(int))
    hi=np.minimum(ref.shape,np.ceil((line.max(0)+15)/pitch).astype(int))
    box=tuple(map(slice,lo,hi))
    relative=line-lo*pitch
    def scaled(img, resolution):
        sub=img[box].astype(np.float32).clip(-120,620)
        sub=ndi.gaussian_filter(sub,.48*resolution/pitch)
        sub=ndi.affine_transform(sub,np.diag(resolution/pitch),
              output_shape=np.floor((hi-lo-1)*pitch/resolution).astype(int)+1,order=1,mode="nearest")
        out=sitk.GetImageFromArray(sub)
        out.SetSpacing([resolution]*3)
        return out
    def field(data, pts, resolution):
        return np.column_stack([ndi.map_coordinates(data[:,:,:,k],pts.T/resolution,
                                     order=1,mode="nearest") for k in (2,1,0)])
    flows=[]
    for res,n in [(1.6,28),(.80,20)]:
        a,b=scaled(ref,res),scaled(mov,res)
        current=[]
        for i,(fixed,moving) in enumerate(((a,b),(b,a))):
            alg=sitk.FastSymmetricForcesDemonsRegistrationFilter()
            alg.SetNumberOfThreads(4)
            alg.SetNumberOfWorkUnits(4)
            alg.SetNumberOfIterations(n)
            alg.SetStandardDeviations(1.6)
            alg.SetMaximumUpdateStepLength(1.1)
            if flows:
                initial=sitk.Resample(flows[i],fixed,sitk.Transform(),sitk.sitkLinear,0.,sitk.sitkVectorFloat64)
                output=alg.Execute(fixed,moving,initial)
            else:
                output=alg.Execute(fixed,moving)
            current.append(output)
        flows=current
    d=field(sitk.GetArrayViewFromImage(flows[0]),relative,res)
    back=field(sitk.GetArrayViewFromImage(flows[1]),relative+d,res)
    return line+d,np.linalg.norm(d+back,axis=1)


def metrics(vol, line, pitch):
    from rca_tube_probe import sections
    im=sections(vol,line,pitch,48,.16)
    y,x=np.ogrid[:48,:48]
    r=np.hypot(y-23.5,x-23.5)*.16
    core=np.mean(im[:,r<.4],axis=1)
    edge=np.median(im[:,(r>2.2)&(r<3.6)],axis=1)
    return dict(core_above_150=int((core>=150).sum()),median_core_hu=round(float(np.median(core)),2),
                median_contrast_hu=round(float(np.median(core-edge)),2))


def transport(s):
    import rca_tube_probe as tube
    ref=s["line"][74]
    pitch=s["pitch"]
    vol=s["vol"]
    s["phase"]={}
    for ph in (67,81):
        raw,cycle=warp_probe(vol[74],vol[ph],ref,pitch)
        centered=tube.recenter(vol[ph],pitch,raw)
        s["line"][ph]=centered
        disp=np.linalg.norm(centered-ref,axis=1)
        s["phase"][ph]=dict(before=metrics(vol[ph],ref,pitch),warped=metrics(vol[ph],raw,pitch),
                             recentered=metrics(vol[ph],centered,pitch),
                             motion_mm=np.percentile(disp,[50,95]).round(3).tolist(),
                             cycle_mm=np.percentile(cycle,[50,95]).round(3).tolist(),
                             update_mm=np.percentile(np.linalg.norm(centered-raw,axis=1),[50,95]).round(3).tolist())
        print(ph,s["phase"][ph],flush=True)
