"""Rebuild the H offline report from approved aggregate results and display images."""

import json
from pathlib import Path
import re
from PIL import Image

ROOT = Path(__file__).resolve().parents[2] / "artifacts"


def build(folder=ROOT / "rca_h_fit_01"):
    def read(name):
        return json.loads((folder / f"{name}.json").read_bytes())

    train, test, windows = map(read, ["training", "test", "windows"])
    if train["fit_views"] != [1, 2] or train["test_view"] != 3 or not train["locked"]:
        raise ValueError("No frozen training split")
    for key in ("primary", "seeded"):
        if test[key]["score"]["used_for_fit"] or test[key]["score"]["blind_dynamic"]:
            raise ValueError("Invalid held interpretation")
    # This template uses fixed example images. Check their correspondence and
    # the evidence class rather than baking measured scores into source code.
    if (
        [train["xa"][v]["reference"] for v in ("1", "2")] != [14, 19]
        or [test[k]["preview_frame"] for k in ("primary", "seeded")] != [16, 15]
        or any(test[k]["ordered"]["matched_runs"] for k in ("primary", "seeded"))
        or train["fit"]["flags"]
    ):
        raise ValueError("Re-evaluate narrative for changed data")
    cards = []
    for code, short, img, frame, stats, audit in [
        (
            "1",
            "1",
            "../rca_h_screen_01/H_S1_F14.png",
            14,
            train["fit"]["views"]["1"],
            "1",
        ),
        (
            "2",
            "2",
            "../rca_h_screen_01/H_S2_F19.png",
            19,
            train["fit"]["views"]["2"],
            "2",
        ),
        ("3", "3", "s3_image.png", 16, test["primary"]["score"], "primary"),
        (
            "3b",
            "3",
            "../rca_h_screen_01/H_S3_F15.png",
            15,
            test["seeded"]["score"],
            "seeded",
        ),
    ]:
        track = f"s{code}_trace.png" if code != "3b" else "s3_ref.png"
        fit = f"s{code}_fit.png"
        for file in [img, track, fit]:
            with Image.open(folder / file) as p:
                if p.size != (240, 240):
                    raise ValueError("Unexpected crop")
        obs = train["xa"][short] if int(short) < 3 else test[audit]["observation"]
        if (
            frame not in obs["accepted_frames"]
            or stats["frames"] != obs["frames"]
            or not 0 < stats["usable"] <= obs["accepted"] <= obs["frames"]
        ):
            raise ValueError("Preview and observation counts disagree")
        cards.append(
            dict(
                id=code,
                seq=int(short),
                frame=frame,
                src=[img, track, fit],
                obs=obs,
                stats=stats,
                audit=test["audit"][audit],
                window=windows.get(code),
            )
        )
    for k, info in windows.items():
        with Image.open(folder / f"s{k}_window.png") as im:
            if im.size != (192 * info["length"], 192):
                raise ValueError("Unexpected short run")
    data = dict(
        cards=cards,
        train=train,
        order=test["primary"]["ordered"],
        shape=test["shape_p95_abs"],
    )
    html = Path(__file__).with_name("rca_h_report.html").read_text(encoding="utf8")
    for target in re.findall(r'(?:src|href)="([^"#?]+?\.html|[^"#?]+?\.png)"', html):
        if "$" not in target and "'" not in target and not (folder / target).is_file():
            raise ValueError(target)
    html = html.replace(
        "__RESULTS__",
        json.dumps(
            data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", r"\u003c"),
    )
    (folder / "index.html").write_text(html, encoding="utf8")
    for tab, name in [("review", "复核同名点"), ("methods", "查看分割与误差")]:
        (folder / (tab + ".html")).write_text(
            f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{name}</title><meta http-equiv="refresh" content="0;url=index.html#{tab}"><a href="index.html#{tab}">{name}</a></html>',
            encoding="utf8",
        )
    print(folder / "index.html")


if __name__ == "__main__":
    build()
