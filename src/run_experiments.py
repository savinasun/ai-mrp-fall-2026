"""Run every experiment of the MRP and write results/*.json.

Stages (each can be run alone with --stage):
  clean        clean 1000-way top-1 on the evaluation subset
  whitebox     FGSM and PGD-10 robust accuracy vs eps, gradients of the attacked model itself
  transfer     black-box transfer: craft on a source model, test on every target model
  corruptions  ImageNet-C style corruptions, 5 types x 5 severities
  occlusion    random PatchDrop and patch shuffling

Example:
    PYTORCH_ENABLE_MPS_FALLBACK=1 python src/run_experiments.py --per-class 50
    python src/run_experiments.py --dataset coco      # COCO object crops -> results/coco/
"""
import argparse
import json
import os
import time

import torch

from attacks import run_attack
from corruptions import CORRUPTIONS, SEVERITIES, patch_drop, patch_shuffle
from coco import PooledHead, load_coco_set
from data import load_eval_set, to_float
from models import ORDER, build, info, pick_device, predict

WB_EPS = [0.1, 0.25, 0.5, 1, 2]        # in units of 1/255
TRANSFER = [("PGD", 8), ("MI-FGSM", 8)]  # (attack, eps in units of 1/255)
DROP = [0.0, 0.1, 0.25, 0.5, 0.75]
GRIDS = [1, 2, 4, 8, 14]
RESULTS = "results"  # results/coco for --dataset coco


def acc(pred, y):
    return (pred == y).float().mean().item()


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=2)


def resume(name, fresh):
    """Return the saved results/<name>.json if it exists (to skip finished work), else `fresh`."""
    path = os.path.join(RESULTS, f"{name}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return fresh


def log(msg, t0):
    print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)


def stage_clean(models, x, y, t0):
    out = {}
    for m, model in models.items():
        out[m] = {**info(m), "n": len(y), "clean_acc": acc(predict(model, x), y)}
        log(f"clean {m}: {out[m]['clean_acc'] * 100:.1f}%", t0)
    save("clean", out)


def stage_whitebox(models, x, y, t0, steps):
    out = resume("whitebox", {"eps_255": WB_EPS, "steps": steps, "n": len(y), "models": {}})
    os.makedirs(f"{RESULTS}/adv", exist_ok=True)
    for m, model in models.items():
        if len(out["models"].get(m, {}).get("PGD", [])) == len(WB_EPS):
            log(f"whitebox {m}: already done, skipping", t0)
            continue
        clean = predict(model, x) == y
        r = out["models"][m] = {"clean_acc": clean.float().mean().item(), "FGSM": [], "PGD": []}
        for a in ["FGSM", "PGD"]:
            for e in WB_EPS:
                kw = {} if a == "FGSM" else {"steps": steps, "early_stop": True}
                xa = run_attack(a, model, x, y, e / 255, **kw)
                ok = predict(model, xa) == y
                r[a].append({"eps_255": e, "acc": ok.float().mean().item(),
                             "asr": (clean & ~ok).sum().item() / max(1, clean.sum().item()),
                             "linf_255": (xa - x).abs().max().item() * 255})
                if a == "PGD" and e == 1:
                    torch.save(xa[:40].clone(), f"{RESULTS}/adv/{m}_pgd_eps1.pt")
                log(f"whitebox {m} {a} eps={e}/255: acc {r[a][-1]['acc'] * 100:.1f}%", t0)
        save("whitebox", out)


def stage_transfer(models, x, y, t0, steps):
    clean = {m: predict(model, x) == y for m, model in models.items()}
    out = resume("transfer", {"configs": [f"{a}@{e}" for a, e in TRANSFER], "steps": steps, "n": len(y),
                              "clean_acc": {m: c.float().mean().item() for m, c in clean.items()}, "pairs": {}})
    for a, e in TRANSFER:
        key = f"{a}@{e}"
        out["pairs"].setdefault(key, {})
        for src, src_model in models.items():
            if src in out["pairs"][key]:
                continue
            xa = run_attack(a, src_model, x, y, e / 255, steps=steps)
            row = out["pairs"][key][src] = {}
            for tgt, tgt_model in models.items():
                ok = predict(tgt_model, xa) == y
                row[tgt] = {"acc": ok.float().mean().item(),
                            "asr": (clean[tgt] & ~ok).sum().item() / max(1, clean[tgt].sum().item())}
            log(f"transfer {key} from {src}: " + "  ".join(
                f"{t}={v['asr'] * 100:.0f}%" for t, v in row.items()), t0)
            save("transfer", out)


def stage_corruptions(models, x, y, t0):
    out = resume("corruptions", None) or {
        "n": len(y), "severities": SEVERITIES,
        "clean": {m: acc(predict(md, x), y) for m, md in models.items()}, "corruptions": {}}
    for c, fn in CORRUPTIONS.items():
        if c in out["corruptions"] and all(len(v) == len(SEVERITIES) for v in out["corruptions"][c].values()):
            log(f"corruption {c}: already done, skipping", t0)
            continue
        out["corruptions"][c] = {m: [] for m in models}
        for s in SEVERITIES:
            xc = fn(x, s)
            for m, model in models.items():
                out["corruptions"][c][m].append(acc(predict(model, xc), y))
            log(f"corruption {c} s={s}: " + "  ".join(
                f"{m}={out['corruptions'][c][m][-1] * 100:.1f}%" for m in models), t0)
        save("corruptions", out)


def stage_occlusion(models, x, y, t0):
    out = {"n": len(y), "drop": DROP, "grids": GRIDS, "patch_drop": {m: [] for m in models},
           "shuffle": {m: [] for m in models}}
    for f in DROP:
        xd = patch_drop(x, f)
        for m, model in models.items():
            out["patch_drop"][m].append(acc(predict(model, xd), y))
        log(f"patch drop {f}: " + "  ".join(f"{m}={out['patch_drop'][m][-1] * 100:.1f}%" for m in models), t0)
    for g in GRIDS:
        xs = patch_shuffle(x, g)
        for m, model in models.items():
            out["shuffle"][m].append(acc(predict(model, xs), y))
        log(f"shuffle {g}x{g}: " + "  ".join(f"{m}={out['shuffle'][m][-1] * 100:.1f}%" for m in models), t0)
    save("occlusion", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["imagenette", "coco"], default="imagenette")
    p.add_argument("--data", default=None, help="default: data/imagenette2-320 or data/coco")
    p.add_argument("--per-class", type=int, default=50)
    p.add_argument("--attack-per-class", type=int, default=20,
                   help="attacks are expensive: use the first k images per class for them")
    p.add_argument("--models", nargs="+", default=ORDER)
    p.add_argument("--stage", nargs="+",
                   default=["clean", "whitebox", "transfer", "corruptions", "occlusion"])
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    t0 = time.time()
    dev = pick_device(args.device)
    global RESULTS
    if args.dataset == "coco":
        RESULTS = "results/coco"
        xu8, y, _ = load_coco_set(args.data or "data/coco", args.per_class)
    else:
        xu8, y, _ = load_eval_set(args.data or "data/imagenette2-320", args.per_class)
    x = to_float(xu8)
    k = args.attack_per_class
    sub = torch.cat([torch.nonzero(y == c).flatten()[:k] for c in y.unique(sorted=False)]).sort().values
    xa_, ya_ = x[sub], y[sub]
    log(f"dataset={args.dataset}  device={dev}  eval images={len(y)}  attack images={len(ya_)}  models={args.models}", t0)
    models = {m: build(m, dev) for m in args.models}
    if args.dataset == "coco":  # score as COCO categories (+ "other"), see coco.py
        models = {m: PooledHead(md).to(dev).eval() for m, md in models.items()}

    for s in args.stage:
        if s == "clean":
            stage_clean(models, x, y, t0)
        elif s == "whitebox":
            stage_whitebox(models, xa_, ya_, t0, args.steps)
        elif s == "transfer":
            stage_transfer(models, xa_, ya_, t0, args.steps)
        elif s == "corruptions":
            stage_corruptions(models, x, y, t0)
        elif s == "occlusion":
            stage_occlusion(models, x, y, t0)
    log("done", t0)


if __name__ == "__main__":
    main()
