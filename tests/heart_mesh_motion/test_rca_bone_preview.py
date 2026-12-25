"""Synthetic geometry, input scope and serialization checks. No SSH or study files."""
import base64
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin
import pytest

from experiments.heart_mesh_dynamic.probes import shade_rca_bone_preview_server as server
from tools import collect_rca_bone_preview as client


def _view():
    # The same 3-D sample is projected at a different point in the second fit.
    angle = .42
    u,v = np.cos(angle),np.sin(angle)
    basis = np.array([[u,-v,0.],[v,u,0.],[0.,0.,1.]])
    q = np.array([-4., 2., 14.])
    focus = np.array([1130.,1090.])
    expected = np.array([180.,90.])
    z = 41.
    xy = ((expected+.5)*388/240-194.)*(810.+z-q[2])/(focus*4)+q[:2]
    # Sparse spots include an off-crop, high-density point and a center target.
    raw = np.array([[*xy,z,1.],[-48.,0.,z,100.],[12.,15.,z,.7]])
    return dict(basis=basis, seeds=[q@basis,np.zeros(3)], focal=focus,
                samples=tuple(raw.T)), expected


def _image(width=240,meta=None):
    x = np.tile(np.arange(width,dtype=np.uint8), (240,1))
    out = BytesIO()
    Image.fromarray(x).save(out,format="PNG",pnginfo=meta)
    return base64.b64encode(out.getvalue()).decode("ascii")


def _bundle():
    return dict(schema=client.SCHEMA,
                groups={k:{s:_image() for s in ids} for k,ids in client.SERIES.items()})


def test_first_pose_native_crop_grayscale_and_dark_signal():
    view,expected = _view()
    encoded = server._bone_thumbnail(view)
    client._check_png(encoded)
    with Image.open(BytesIO(base64.b64decode(encoded))) as im:
        assert im.size==(240,240) and im.mode=="L" and im.info=={}
        pixels = np.asarray(im)
    y,x = np.where(pixels[:128,150:220]<80)
    assert len(x)>3
    np.testing.assert_allclose([x.mean()+150,y.mean()],expected,atol=.7)
    assert np.median(pixels)>pixels[90,180]+70
    assert np.min(pixels[:,0:25])>120


def test_blank_projection_and_changed_reference_are_rejected(monkeypatch):
    view,_ = _view()
    view["samples"] = (*view["samples"][:3],np.zeros(3))
    with pytest.raises(ValueError):
        server._bone_thumbnail(view)
    monkeypatch.setattr(server,"_locate",lambda *a: {"1":None})
    monkeypatch.setattr(server,"link_ct",lambda *a: (dict(eligible=True),[]))
    monkeypatch.setattr(server,"ct_bone_cloud",lambda a: (None,None,None))
    monkeypatch.setattr(server,"_ct_camera",lambda p:dict(series=1))
    monkeypatch.setattr(server,"_load",lambda *a:(None,None,None))
    monkeypatch.setattr(server,"ct_view",lambda *a,**k: (dict(passed=False,held_after=.1),None))
    for match in (dict(passed=True,held_after=.1),dict(passed=False,held_after=.2)):
        with pytest.raises(ValueError,match="reproduce"):
            server._preview_group(None,dict(runs={"1":{}},reference={"1":match}))


def test_scope_check_precedes_file_access(monkeypatch):
    monkeypatch.setattr(server.logging,"disable",lambda *args:None)
    plan = {lab:dict(label=lab,runs={s:{} for s in series}) for lab,series in client.SERIES.items()}
    plan["A"]["runs"]["6"] = {}
    with pytest.raises(ValueError,match="Unexpected target"):
        server.bone_previews(None,plan)


@pytest.mark.parametrize("suffix",[".json",".js"])
def test_local_readback_rejects_unexpected_code_or_metadata(tmp_path,suffix):
    data = _bundle()
    path = tmp_path/("demo"+suffix)
    path.write_text(client._serialize(data,suffix),encoding="ascii")
    assert client.read_bundle(path)==data
    if suffix==".js":
        assert path.read_text(encoding="ascii").startswith("window.RCA_BONE={")
    with path.open("a",encoding="ascii") as f:
        f.write("alert(0);")
    with pytest.raises(ValueError):
        client.read_bundle(path)
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Subject","test-only")
    for img in [_image(239),_image(meta=meta),_image()+"abcd"]:
        data["groups"]["A"]["1"] = img
        with pytest.raises(ValueError):
            client.validate(data)


def test_extra_fields_rejected():
    bundle = _bundle()
    bundle["groups"]["B"]["extra"] = "value"
    with pytest.raises(ValueError):
        client.validate(bundle)
    bundle = _bundle()
    bundle["names"] = []
    with pytest.raises(ValueError):
        client.validate(bundle)


def test_remote_bundled_source_loads_without_package(tmp_path):
    probes = Path(server.__file__).parent
    src = probes.parents[2]/"ctdr_pipeline"/"heart_mesh_motion"
    hashes = {}
    for name in ("shade_rca_cine_server","shade_rca_ct_link","shade_rca_ct_grid",
                 "xa_ct_project","shade_rca_ct_server"):
        content = ((probes if name.startswith("shade_") else src)/(name+".py")).read_text(encoding="utf8")
        if name=="shade_rca_cine_server":
            content=content.split("def collect_cines(")[0]
        hashes[name]=client._sha(content.encode("utf8"))
    script = client.preview_code({},tmp_path,hashes)
    namespace = dict(__package__=None)
    exec(script[:script.index("plan={")],namespace)
    view,_ = _view()
    assert namespace["_bone_thumbnail"](view)==server._bone_thumbnail(view)
    hashes["xa_ct_project"]="unexpected"
    with pytest.raises(ValueError,match="frozen fit"):
        client.preview_code({},tmp_path,hashes)
