#!/usr/bin/env python3
"""Line-free HC-183 with the writer excluded by the data preparer restored (IJDAR revision, sensitivity S3).

The raw right-handed folder camera_originals/Right-Handed/P3 was excluded before release as a writer-level outlier in
stroke width and ink measures (dataset/metadata/excluded_writers.csv). run_s3_sensitivity.py re-included it for the
whole-photograph representations; this script does the same for the line-free text block, the main estimate.
The eight raw photographs are loaded and rotated as in extract_stroke_features.load_any, and the line-free HC-183 is
computed exactly as run_layout_check.job (printed lines removed at 1,536 px, HC-183 ink at 768 px cropped to the text
block); the function is first checked to reproduce hc183_textblock on released images.
Evaluation (linear SVM, condition A, 20 repetitions of five-fold writer CV) for 42 and 43 writers: writer BA,
999 whole-writer permutations with folds redrawn, and ink density + photo intensity regressed out within training
folds (with the adjusted pipeline refitted under every permutation).
Writes <dev>/features/linefree_excluded_writer.npz and <dev>/linefree_excluded_writer.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_layout_check as lc  # noqa: E402
from run_crop_evaluation import image_to_ink, ink_features  # noqa: E402

DEV = ROOT / "results/ijdar_dev_2026-11-12"
BASE = ROOT / "results/final42_2026-10-19"
RAW = ROOT / "camera_originals/Right-Handed/P3"


def paragraph_files(folder):                     # as extract_stroke_features.paragraph_files
    named = sorted(folder.glob("paragraph_*.jpg"))
    return named if named else sorted(folder.glob("*.jpg"))


def load_raw(path):                               # as extract_stroke_features.load_any for raw camera files
    with Image.open(path) as im:
        w, h = im.size
        return im.rotate(270 if h > w else 180, expand=True).convert("L")


def linefree_hc183(gray):
    a = np.asarray(gray.resize((lc.W, round(lc.W * gray.height / gray.width)), Image.Resampling.LANCZOS), np.float32)
    ink, _ = lc.ink_of(a); lines, _ = lc.ruled_lines(a)
    bx = lc.text_box(ink & ~lines)
    ink768 = image_to_ink(gray) > 0
    lm = np.asarray(Image.fromarray(lines.astype(np.uint8) * 255).resize(ink768.shape[::-1], Image.Resampling.BILINEAR)) > 0
    s = ink768.shape[1] / lc.W; r0, r1, c0, c1 = (int(round(v * s)) for v in bx)
    return ink_features((ink768 & ~lm)[r0:r1, c0:c1].astype(np.float32))


def main():
    import run_final_experiments as rf
    import run_pitfall_analyses as pf
    import run_posthoc_confound_analyses as pc
    D = rf.Data(BASE)
    lay = np.load(DEV / "features/layout.npz", allow_pickle=True)
    H = lay["hc183_textblock"].astype(float)
    for i in range(0, len(D.meta), 48):           # reproduce the stored line-free features on released images
        with Image.open(ROOT / "dataset" / D.meta.relative_path[i]) as im:
            g = im.convert("L").copy()
        assert np.abs(linefree_hc183(g) - H[i]).max() == 0, D.meta.image_id[i]
    print("line-free HC-183 reproduced on released images", flush=True)

    files = paragraph_files(RAW); assert len(files) == 8, files
    X3 = np.array([linefree_hc183(load_raw(f)) for f in files], float)
    ex = pd.read_csv(BASE / "features/excluded_images.csv"); XE = np.load(BASE / "features/features_excluded.npz")
    k = (ex.writer_id == "R_rawP3").to_numpy(); assert k.sum() == 8
    cov3 = np.column_stack([XE["style6"][k][:, 2], XE["global_intensity"][k]])   # ink density, photo intensity
    np.savez_compressed(DEV / "features/linefree_excluded_writer.npz", image_id=ex.image_id[k].to_numpy(),
                        hc183_textblock=X3, covariates=cov3)

    cov42 = np.column_stack([D.desc.ink_density.to_numpy(), D.X["global_intensity"]])
    sets = {42: (H, D.y, D.w, D.para, cov42),
            43: (np.vstack([H, X3]), np.concatenate([D.y, ex.label[k]]), np.concatenate([D.w, ex.writer_id[k]]),
                 np.concatenate([D.para, ex.paragraph_number[k]]), np.vstack([cov42, cov3]))}
    P = Parallel(8); rows = []
    for n, (X, y, w, para, cov) in sets.items():
        wr = np.array(sorted(set(w))); wl = pd.Series(y, w).groupby(level=0).first().loc[wr]
        ba = [P(delayed(pf.svm_A_writer_ba)(X, y, w, para, s) for s in rf.SEEDS)][0]
        obs = float(np.mean([b[0] for b in ba]))
        adj = float(np.mean(P(delayed(pc.cv_A)(X, y, w, para, s, None, cov) for s in rf.SEEDS)))
        rng = np.random.default_rng(2029); perms = [pd.Series(rng.permutation(wl.to_numpy()), wr) for _ in range(999)]
        def stat(lab, c):
            yy = lab.reindex(w).to_numpy()
            return float(np.mean([pc.cv_A(X, yy, w, para, s, None, c) for s in rf.SEEDS]))
        null = np.array(P(delayed(stat)(pl, None) for pl in perms))
        nadj = np.array(P(delayed(stat)(pl, cov) for pl in perms))
        rows.append(dict(writers=n, left=int((wl == 1).sum()), right=int((wl == 0).sum()), A=obs,
                         A_sd=float(np.std([b[0] for b in ba], ddof=1)), p=float((np.sum(null >= obs - 1e-12) + 1) / 1000),
                         adj=adj, adj_p=float((np.sum(nadj >= adj - 1e-12) + 1) / 1000)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(DEV / "linefree_excluded_writer.csv", index=False)


if __name__ == "__main__":
    main()
