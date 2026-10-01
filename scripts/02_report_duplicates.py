#!/usr/bin/env python
"""Report duplicate candidates for manual confirmation.

Writes, under artifacts/dedup/:
  - duplicate_candidates.csv   every candidate cluster and its members
  - contact_sheet_page*.png    visual proof: the images side by side

A candidate = identical dHash. It is *confirmed* as the same photo when the
native-resolution pixel MAD <= --max-image-mad.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plantseg_xfer.data.dedup import image_mad, image_signature  # noqa: E402
from plantseg_xfer.data.manifest import load_manifest            # noqa: E402
from plantseg_xfer.paths import artifacts_dir, data_root as default_data_root  # noqa: E402

THUMB_H = 150
PAGE_W = 1500


def _font(size: int):
    for p in ("/System/Library/Fonts/Supplemental/Arial.ttf",
              "/System/Library/Fonts/Helvetica.ttc",
              "/Library/Fonts/Arial.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _thumb(path: Path, height: int = THUMB_H) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGB")
        w = max(1, int(im.width * height / im.height))
        return im.resize((w, height), Image.BILINEAR)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--max-image-mad", type=float, default=1.0)
    ap.add_argument("--per-page", type=int, default=6)
    ap.add_argument("--max-pages", type=int, default=6)
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else default_data_root()
    manifest = Path(args.manifest) if args.manifest else artifacts_dir() / "manifest.csv"
    out = Path(args.out_dir) if args.out_dir else artifacts_dir() / "dedup"
    out.mkdir(parents=True, exist_ok=True)

    df = load_manifest(manifest).reset_index(drop=True)

    # cluster-level facts
    rows = []
    for cid, g in df.groupby("exact_cluster_id"):
        if len(g) < 2:
            continue
        recs = list(g.itertuples())
        sigs = [image_signature(root / r.image_path) for r in recs]
        mads = [image_mad(sigs[i], sigs[j])
                for i in range(len(sigs)) for j in range(i + 1, len(sigs))]
        masks = [np.asarray(Image.open(root / r.mask_path)) for r in recs]
        mask_id = (all(m.shape == masks[0].shape for m in masks)
                   and all(np.array_equal(masks[0], m) for m in masks))
        max_mad = float(max(mads))
        confirmed = max_mad <= args.max_image_mad
        kind = ("true_duplicate" if (confirmed and mask_id) else
                "reused_conflicting_mask" if confirmed else
                "different_photo")
        rows.append(dict(
            exact_cluster_id=int(cid), size=len(g), max_image_mad=max_mad,
            confirmed_same_photo=confirmed, mask_identical=mask_id, kind=kind,
            n_plants=g["plant"].nunique(), n_diseases=g["disease"].nunique(),
            n_splits=g["split"].nunique(), cross_crop=g["plant"].nunique() > 1,
            plants="|".join(sorted(g["plant"].unique())),
            diseases="|".join(sorted(g["disease"].unique())),
            names="|".join(sorted(g["name"])),
        ))
    C = pd.DataFrame(rows).sort_values(["kind", "size"], ascending=[True, False])

    members = df[df["exact_cluster_id"].isin(C["exact_cluster_id"])].copy()
    members = members.merge(
        C[["exact_cluster_id", "kind", "max_image_mad", "mask_identical",
           "confirmed_same_photo", "cross_crop"]],
        on="exact_cluster_id", how="left")
    members = members[["exact_cluster_id", "kind", "max_image_mad", "mask_identical",
                       "cross_crop", "name", "plant", "disease", "split",
                       "mask_value", "dup_keep", "image_path", "mask_path"]]
    csv_path = out / "duplicate_candidates.csv"
    members.sort_values(["exact_cluster_id", "name"]).to_csv(csv_path, index=False)

    # absolute paths, so images can be opened directly
    abs_df = members.copy()
    abs_df["abs_image_path"] = abs_df["image_path"].map(lambda p: str(root / p))
    abs_df["abs_mask_path"] = abs_df["mask_path"].map(lambda p: str(root / p))
    abs_df.to_csv(out / "duplicate_images.csv", index=False)

    # human-readable, grouped, with full image labels
    title = {
        "reused_conflicting_mask":
            "SAME PHOTO, DIFFERENT MASK (one image reused across crop/disease labels) -- WOULD BE COLLAPSED",
        "true_duplicate":
            "SAME PHOTO AND SAME MASK (true duplicate) -- WOULD BE COLLAPSED",
        "different_photo":
            "HASH-ALIKE BUT DIFFERENT PHOTO -- KEPT (not a duplicate)",
    }
    lines = [
        "PlantSeg duplicate candidates -- for manual confirmation",
        f"a candidate = identical dHash; confirmed same-photo = native pixel MAD <= {args.max_image_mad}",
        f"root = {root}",
        "",
    ]
    for kind in ("reused_conflicting_mask", "true_duplicate", "different_photo"):
        sub = C[C.kind == kind]
        if sub.empty:
            continue
        lines += ["=" * 108, f"{title[kind]}   ({len(sub)} clusters)", "=" * 108]
        for _, c in sub.sort_values(["cross_crop", "size"], ascending=[False, False]).iterrows():
            lines.append("")
            lines.append(
                f"[cluster {int(c.exact_cluster_id)}] MAD={c.max_image_mad:.2f} "
                f"masks={'identical' if c.mask_identical else 'DIFFERENT'} "
                f"cross_crop={c.cross_crop} n_crops={c.n_plants} n_splits={c.n_splits}")
            g = df[df.exact_cluster_id == c.exact_cluster_id].sort_values("name")
            for r in g.itertuples():
                lines.append(f"   {'KEEP' if r.dup_keep else 'DROP'}  {r.image_path}")
                lines.append(
                    f"        plant={r.plant!r}  disease={r.disease!r}  "
                    f"split={r.split}  mask_value={r.mask_value}")
                lines.append(f"        mask={r.mask_path}")
        lines.append("")
    txt_path = out / "duplicate_candidates.txt"
    txt_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"candidate clusters: {len(C)}")
    print(C["kind"].value_counts().to_string())
    print(f"\nwrote {csv_path}")
    print(f"wrote {abs_df.shape[0]} rows -> {out / 'duplicate_images.csv'}")
    print(f"wrote {txt_path}")

    # ---- split / crop overlap breakdown ----
    conf = C[C.confirmed_same_photo]

    def split_combo(cid):
        return "+".join(sorted(df[df.exact_cluster_id == cid]["split"].unique()))

    def crop_combo(cid):
        n = df[df.exact_cluster_id == cid]["plant"].nunique()
        return "single-crop" if n == 1 else "cross-crop"

    print("\nCONFIRMED same-photo clusters by split combination:")
    print(conf.exact_cluster_id.map(split_combo).value_counts().to_string())
    print("\nCONFIRMED same-photo clusters by crop combination:")
    print(conf.exact_cluster_id.map(crop_combo).value_counts().to_string())
    multi = conf[conf.exact_cluster_id.map(lambda c: df[df.exact_cluster_id == c]["split"].nunique() > 1)]
    print(f"\nconfirmed clusters spanning >1 official split: {len(multi)}")
    print(f"confirmed clusters spanning >1 crop          : {int(conf.cross_crop.sum())}")

    # ---- selection for the contact sheets ----
    conf = C[C.confirmed_same_photo]
    sel = pd.concat([
        conf[conf.cross_crop & ~conf.mask_identical].sort_values("size", ascending=False).head(8),
        conf[~conf.cross_crop & ~conf.mask_identical].sort_values("size", ascending=False).head(10),
        conf[conf.mask_identical].head(4),
        C[~C.confirmed_same_photo].sort_values("max_image_mad").head(6),
    ]).drop_duplicates("exact_cluster_id").head(args.per_page * args.max_pages)

    font, small = _font(15), _font(12)
    for page in range(args.max_pages):
        chunk = sel.iloc[page * args.per_page:(page + 1) * args.per_page]
        if chunk.empty:
            break
        blocks = []
        for _, c in chunk.iterrows():
            g = df[df.exact_cluster_id == c.exact_cluster_id].sort_values("name")
            thumbs = []
            for r in g.itertuples():
                cap = (f"{r.plant} / {r.disease}\n"
                       f"split={r.split}  mask={r.mask_value}  keep={r.dup_keep}")
                thumbs.append((_thumb(root / r.image_path), cap))
            header = (f"cluster {int(c.exact_cluster_id)} | {c.kind} | max image MAD "
                      f"{c.max_image_mad:.2f} | masks "
                      f"{'identical' if c.mask_identical else 'DIFFERENT'} | "
                      f"crops={c.plants}")
            blocks.append((header, thumbs))

        heights = [26 + THUMB_H + 40 for _ in blocks]
        canvas = Image.new("RGB", (PAGE_W, sum(heights) + 20), "white")
        draw = ImageDraw.Draw(canvas)
        y = 10
        for (header, thumbs), h in zip(blocks, heights):
            draw.text((10, y), header, fill="black", font=font)
            y += 24
            x = 10
            for th, cap in thumbs:
                if x + th.width > PAGE_W - 10:
                    break
                canvas.paste(th, (x, y))
                draw.multiline_text((x, y + th.height + 3), cap, fill=(40, 40, 40), font=small)
                x += th.width + 10
            y += THUMB_H + 40
        p = out / f"contact_sheet_page{page + 1}.png"
        canvas.save(p)
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
