"""OOD / referral metrics for the uncertainty study (RQ4 / E12).

Everything here is label-free except for a single binary flag per image ---
"is this image from the held-out domain?" --- which the split already provides.
The scores themselves come from :mod:`plantseg_xfer.engine.uncertainty`.

Two questions are answered:

* **Can uncertainty rank out-of-domain above in-domain?** -> :func:`auroc`.
* **If we send the most-uncertain images to a human, do we catch the OOD ones?**
  -> :func:`referral_curve`.

A third helper, :func:`spearman`, answers "does uncertainty track the *severity*
error?" --- i.e. is a wrong severity number also an uncertain one?
"""
from __future__ import annotations

import numpy as np


def auroc(scores, labels) -> float:
    """P(score of an out-of-domain image > score of an in-domain one).

    ``scores`` must be oriented so that *higher means more uncertain*. Ties
    count a half. Returns NaN if either class is empty.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    pos, neg = scores[labels], scores[~labels]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def referral_curve(scores, labels, coverages=None) -> list[dict]:
    """Precision/recall of OOD detection as a function of referral budget.

    Images are ranked most-uncertain first; ``coverage`` is the fraction sent
    to a human. ``precision`` = share of referred images that are truly
    out-of-domain; ``recall`` = share of all OOD images caught.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    if coverages is None:
        coverages = [0.05, 0.1, 0.2, 0.3, 0.5]
    ranked = labels[np.argsort(-scores, kind="mergesort")]
    n = ranked.size
    n_pos = int(ranked.sum())
    out = []
    for c in coverages:
        k = max(1, min(n, int(round(c * n))))
        sel = ranked[:k]
        out.append({
            "coverage": round(float(c), 3),
            "n_referred": int(k),
            "precision": round(float(sel.mean()), 4),
            "recall": round(float(sel.sum() / n_pos), 4) if n_pos else float("nan"),
        })
    return out


def risk_coverage(scores, errors, coverages=None) -> list[dict]:
    """Mean severity error on the images *kept* after referring the most-uncertain.

    A useful uncertainty score should make the kept-set error fall as the
    referral budget grows.
    """
    scores = np.asarray(scores, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    if coverages is None:
        coverages = [0.0, 0.1, 0.2, 0.3, 0.5]
    order = np.argsort(scores, kind="mergesort")        # most certain first
    ranked = errors[order]
    n = ranked.size
    out = []
    for c in coverages:
        keep = max(1, int(round((1.0 - c) * n)))
        out.append({
            "coverage": round(float(c), 3),
            "n_kept": int(keep),
            "mae_kept": round(float(ranked[:keep].mean()), 4),
        })
    return out


def spearman(a, b) -> float:
    """Rank correlation (used for 'does uncertainty track severity error?')."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])
