"""Is the ConvNeXt-T vs Swin-T gap bigger than sampling noise? Paired tests on the matched pair.

Both models are scored on the *same* images, so the right comparison is paired:
  * exact McNemar test on the discordant images (one model right, the other wrong), and
  * a paired bootstrap (resampling images, 10k draws) for a 95% CI of the accuracy difference.
Transfer ASRs are compared the same way, resampling the shared attack images.

Recomputes per-image correctness with the same seeds as run_experiments.py, checks it against
results/*.json and writes results/significance.json.

    python src/significance.py
    python src/significance.py --dataset coco   # -> results/coco/significance.json
"""
import argparse
import json
import math

import numpy as np
import torch

from attacks import run_attack
from corruptions import CORRUPTIONS, SEVERITIES, patch_drop, patch_shuffle
from coco import PooledHead, load_coco_set
from data import load_eval_set, to_float
from models import build, pick_device, predict

A, B = "convnext_t", "swin_t"
N_BOOT = 10_000


def mcnemar_exact(a_ok, b_ok):
    """Two-sided exact binomial McNemar test on the discordant pairs."""
    n01 = int((a_ok & ~b_ok).sum())
    n10 = int((~a_ok & b_ok).sum())
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def boot_ci(diff_fn, n, seed=0):
    rng = np.random.default_rng(seed)
    d = np.array([diff_fn(rng.integers(0, n, n)) for _ in range(N_BOOT)])
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def compare(name, a_ok, b_ok):
    """a_ok, b_ok: bool [N] (per image) or float [N] (per-image mean over many conditions)."""
    a_ok, b_ok = np.asarray(a_ok), np.asarray(b_ok)
    diff = float(a_ok.mean() - b_ok.mean())
    r = {"test": name, "n": len(a_ok), "acc_" + A: float(a_ok.mean()), "acc_" + B: float(b_ok.mean()),
         "diff": diff, "ci95": boot_ci(lambda i: a_ok[i].mean() - b_ok[i].mean(), len(a_ok))}
    if a_ok.dtype == bool:
        r["mcnemar_p"] = mcnemar_exact(a_ok, b_ok)
    print(f"{name:34s} {A}={r['acc_' + A] * 100:5.1f}%  {B}={r['acc_' + B] * 100:5.1f}%  "
          f"diff={diff * 100:+5.1f}pp  CI=[{r['ci95'][0] * 100:+.1f}, {r['ci95'][1] * 100:+.1f}]"
          + (f"  p={r['mcnemar_p']:.2g}" if "mcnemar_p" in r else ""), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["imagenette", "coco"], default="imagenette")
    args = ap.parse_args()
    res_dir = "results/coco" if args.dataset == "coco" else "results"
    dev = pick_device()
    if args.dataset == "coco":
        xu8, y, _ = load_coco_set("data/coco", 50)
    else:
        xu8, y, _ = load_eval_set("data/imagenette2-320", 50)
    x = to_float(xu8)
    sub = torch.cat([torch.nonzero(y == c).flatten()[:20] for c in y.unique(sorted=False)]).sort().values
    xa, ya = x[sub], y[sub]
    models = {m: build(m, dev) for m in [A, B]}
    if args.dataset == "coco":
        models = {m: PooledHead(md).to(dev).eval() for m, md in models.items()}
    ok = lambda m, xx, yy: (predict(models[m], xx) == yy).numpy()  # noqa: E731
    out = []

    wb = json.load(open(f"{res_dir}/whitebox.json"))
    for atk, eps in [("FGSM", 0.5), ("PGD", 0.25), ("PGD", 0.5)]:
        res = {}
        for m in models:
            kw = {} if atk == "FGSM" else {"steps": 10, "early_stop": True}
            res[m] = ok(m, run_attack(atk, models[m], xa, ya, eps / 255, **kw), ya)
            ref = next(p["acc"] for p in wb["models"][m][atk] if p["eps_255"] == eps)
            print(f"  check {m} {atk}@{eps}: {res[m].mean():.3f} vs {res_dir}/whitebox.json {ref:.3f}")
        out.append(compare(f"white-box {atk} eps={eps}/255", res[A], res[B]))
        both = ok(A, xa, ya) & ok(B, xa, ya)  # no head start: only images both get right when clean
        out.append(compare(f"  same start: white-box {atk} eps={eps}/255", res[A][both], res[B][both]))

    # transfer asymmetry: ASR of ConvNeXt->Swin vs Swin->ConvNeXt, over images both get right
    for atk in ["PGD", "MI-FGSM"]:
        x_from = {m: run_attack(atk, models[m], xa, ya, 8 / 255, steps=10) for m in models}
        clean = {m: ok(m, xa, ya) for m in models}
        flip_ab = clean[B] & ~ok(B, x_from[A], ya)     # crafted on A, fools B
        flip_ba = clean[A] & ~ok(A, x_from[B], ya)     # crafted on B, fools A
        both = clean[A] & clean[B]
        r = compare(f"transfer {atk}@8: {A}->{B} vs {B}->{A}", flip_ab[both], flip_ba[both])
        r["note"] = "accuracies here are attack success rates on images both models classify correctly"
        out.append(r)

    per_img = {m: [] for m in models}
    for c, fn in CORRUPTIONS.items():
        cur = {m: [] for m in models}
        for s in SEVERITIES:
            xc = fn(x, s)
            for m in models:
                cur[m].append(ok(m, xc, y))
        out.append(compare(f"corruption {c} (mean s1-5)", *[np.mean(cur[m], 0) for m in models]))
        for m in models:
            per_img[m] += cur[m]
    out.append(compare("all 5 corruptions (mean of 25)", *[np.mean(per_img[m], 0) for m in models]))
    both_full = ok(A, x, y) & ok(B, x, y)
    out.append(compare("  same start: all 5 corruptions", *[np.mean(per_img[m], 0)[both_full] for m in models]))

    xd = patch_drop(x, 0.75)
    out.append(compare("PatchDrop 75%", ok(A, xd, y), ok(B, xd, y)))
    out.append(compare("  same start: PatchDrop 75%", ok(A, xd, y)[both_full], ok(B, xd, y)[both_full]))
    xs = patch_shuffle(x, 14)
    out.append(compare("patch shuffle 14x14", ok(A, xs, y), ok(B, xs, y)))
    out.append(compare("  same start: patch shuffle 14x14", ok(A, xs, y)[both_full], ok(B, xs, y)[both_full]))
    out.append(compare("clean", ok(A, x, y), ok(B, x, y)))

    with open(f"{res_dir}/significance.json", "w") as f:
        json.dump({"a": A, "b": B, "n_boot": N_BOOT, "tests": out}, f, indent=2)


if __name__ == "__main__":
    main()
