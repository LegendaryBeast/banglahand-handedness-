#!/usr/bin/env python3
"""CSAFE: does the pre-specified result depend on which 48 right-handed writers were drawn? (IJDAR revision, post hoc)

The pre-specified cohort (protocol.json) is all 48 left-handed writers and 48 of the 423 right-handed writers drawn with
seed 20261108. Here the pre-specified descriptor (HC-183 on the text block, extract_csafe_features.hand_job) is computed
for the nine protocol pages of every right-handed writer (pages fetched by fetch_csafe_pages.py into
external/csafe_v2/extra/), and the unchanged protocol (linear SVM, five-fold writer CV, 20 repetitions; condition A and
condition X = model A applied to the later-session pages) is rerun on 50 alternative balanced cohorts: the same 48
left-handed writers and 48 right-handed writers drawn at random (seeds 31001-31050). Each cohort also gets a
199-permutation test of condition A (whole-writer labels permuted, folds redrawn). All 423 right-handed writers are not
pooled at once because the protocol's unweighted SVM and zero threshold assume balanced classes.
Writes results/csafe_ijdar_2026-11-12/features/csafe_hc183_tb_right_all.npz and csafe_right_subsamples.csv.
"""
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CS = ROOT / "external/csafe_v2"
OUT = ROOT / "results/csafe_ijdar_2026-11-12"
PARA = {(1, "LND", 1): 1, (1, "LND", 2): 2, (1, "LND", 3): 3, (1, "WOZ", 1): 4, (1, "WOZ", 2): 5, (1, "WOZ", 3): 6,
        (2, "LND", 1): 7, (2, "WOZ", 1): 8, (3, "WOZ", 1): 9}
N_DRAWS, N_PERM = 50, 199


def hc183_tb(rel):
    """HC-183 on the text block exactly as extract_csafe_features.hand_job (hc183_tb)."""
    import run_crop_evaluation as rc
    with Image.open(CS / rel) as im:
        g = im.convert("L").copy()
    ink = rc.image_to_ink(g) > 0
    rows = np.flatnonzero(ink.mean(1) > 0.01); cols = np.flatnonzero(ink.mean(0) > 0.005)
    r0, r1 = np.percentile(rows, [0.5, 99.5]).astype(int); c0, c1 = np.percentile(cols, [0.5, 99.5]).astype(int)
    p = 5
    return rc.ink_features(ink[max(0, r0 - p):r1 + p, max(0, c0 - p):c1 + p].astype(np.float32))


class Cohort:
    """Minimal data object for run_csafe_evaluation.cv_ba."""
    def __init__(self, meta, X):
        self.meta = meta.reset_index(drop=True); self.X = X
        self.w = self.meta.writer_id.to_numpy(); self.para = self.meta.paragraph_number.to_numpy()
        wt = self.meta.groupby("writer_id").label.first().sort_index()
        self.writers, self.wlabels = wt.index.to_numpy(), wt.to_numpy()


def evaluate(meta, X, perm_seed=None):
    import run_csafe_evaluation as ce
    D = Cohort(meta, X); lab = pd.Series(D.wlabels, D.writers)
    a, x = ce.mean_ba(D, D.X, lab)
    if perm_seed is None:
        return a, x, np.nan
    rng = np.random.default_rng(perm_seed)
    null = [ce.mean_ba(D, D.X, pd.Series(rng.permutation(D.wlabels), D.writers))[0] for _ in range(N_PERM)]
    return a, x, (np.sum(np.array(null) >= a - 1e-12) + 1) / (N_PERM + 1)


def main():
    survey = pd.read_csv(CS / "surveydata_v2.csv", dtype={"wid": str})
    rows = []
    for f in sorted(list(CS.glob("selected/Session */*.png")) + list(CS.glob("extra/Session */*.png"))):
        m = re.match(r"w(\d+)_s(\d+)_p(\w+)_r(\d+)\.png", f.name)
        wid, s, p, r = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
        rows.append(dict(image_id=f.stem, writer_id=f"CSAFE_{wid}", wid=wid, paragraph_number=PARA[(s, p, r)],
                         relative_path=str(f.relative_to(CS))))
    meta = pd.DataFrame(rows).merge(survey[["wid", "hand"]], on="wid", how="left")
    assert meta.hand.isin(["left", "right"]).all()
    meta["label"] = (meta.hand == "left").astype(int)
    meta = meta.sort_values(["writer_id", "paragraph_number"]).reset_index(drop=True)
    assert (meta.groupby("writer_id").size() == 9).all()
    print(meta.groupby("hand").writer_id.nunique().to_dict(), "writers", len(meta), "pages", flush=True)

    cache = OUT / "features/csafe_hc183_tb_right_all.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True); assert list(z["image_id"]) == list(meta.image_id); X = z["hc183_tb"]
    else:
        with ProcessPoolExecutor(8) as ex:
            X = np.array(list(ex.map(hc183_tb, meta.relative_path, chunksize=8)))
        np.savez_compressed(cache, image_id=meta.image_id.to_numpy(), hc183_tb=X)
    X = X.astype(float)
    pre = pd.read_csv(OUT / "features/csafe_meta.csv", dtype={"wid": str})
    h = np.load(OUT / "features/csafe_hand.npz", allow_pickle=True)
    idx = meta.reset_index().set_index("image_id").loc[pre.image_id, "index"].to_numpy()
    print("stored hc183_tb reproduced: max abs diff", float(np.abs(X[idx] - h["hc183_tb"]).max()), flush=True)

    out = []
    a, x, _ = evaluate(meta.iloc[idx], X[idx])
    out.append(dict(cohort="pre-specified (seed 20261108)", A=a, X=x, p_A=np.nan)); print(out[-1], flush=True)
    left = sorted(meta.writer_id[meta.label == 1].unique()); pre_right = set(meta.writer_id[(meta.label == 0) & meta.writer_id.isin(pre.writer_id)])
    right = sorted(meta.writer_id[meta.label == 0].unique())
    draws = []
    for d in range(1, N_DRAWS + 1):
        pick = list(np.random.default_rng(31000 + d).choice(right, 48, replace=False))
        draws.append((d, pick))
    res = Parallel(8)(delayed(lambda d, pick: (d, len(set(pick) & pre_right),
                                               *evaluate(meta[meta.writer_id.isin(left + pick)],
                                                         X[meta.writer_id.isin(left + pick).to_numpy()], 40000 + d)))(d, pick)
                      for d, pick in draws)
    for d, overlap, a, x, p in res:
        out.append(dict(cohort=f"draw {d}", overlap_with_prespecified=overlap, A=a, X=x, p_A=p))
    T = pd.DataFrame(out); T.to_csv(OUT / "csafe_right_subsamples.csv", index=False)
    dr = T[T.cohort.str.startswith("draw")]
    print(f"draws: A mean {dr.A.mean():.3f} (5-95%: {dr.A.quantile(.05):.3f}-{dr.A.quantile(.95):.3f}, min {dr.A.min():.3f}); "
          f"X mean {dr.X.mean():.3f} (min {dr.X.min():.3f}); p_A < 0.05 in {(dr.p_A < 0.05).sum()}/{len(dr)}", flush=True)


if __name__ == "__main__":
    main()
