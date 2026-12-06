"""Turn results/*.json into the figures used in the slides (figures/*.png) and a markdown
summary (results/summary.md).

    python src/make_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from corruptions import CORRUPTIONS, patch_drop, patch_shuffle  # noqa: E402
from data import load_eval_set, to_float  # noqa: E402
from models import ORDER, ZOO  # noqa: E402

# Cool hues = CNNs, warm hues = Transformers. Marker shape is the second (non-color) cue.
COLOR = {"convnext_t": "#257de0", "resnet50": "#00b894", "swin_t": "#f47230", "vit_b16": "#f2a600"}
MARKER = {"convnext_t": "o", "resnet50": "o", "swin_t": "s", "vit_b16": "s"}
NAME = {m: ZOO[m][3] for m in ZOO}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "axes.linewidth": 1, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 1, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


RES, FIG = "results", "figures"  # results/coco, figures/coco for --dataset coco


def load(name):
    with open(f"{RES}/{name}.json") as f:
        return json.load(f)


def line(ax, xs, ys, m, label=True):
    ax.plot(xs, ys, color=COLOR[m], lw=2, marker=MARKER[m], ms=6.5, mec="white", mew=1.5,
            solid_capstyle="round", solid_joinstyle="round", label=NAME[m] if label else None, zorder=3)


def legend_below(fig, ax, ncol=4):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 0.0), handlelength=2.2,
               fontsize=10.5, labelcolor=INK)


def pct_axis(ax, top=100):
    ax.set_ylim(-3, top)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))


# ------------------------------------------------------------------------------ figures
def fig_whitebox():
    r = load("whitebox")
    eps = r["eps_255"]
    xs = list(range(len(eps) + 1))
    labels = ["clean"] + [f"{e:g}" for e in eps]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, a, title in zip(axes, ["FGSM", "PGD"], ["FGSM (1 step)", f"PGD-{r['steps']} (white-box)"]):
        for m in ORDER:
            d = r["models"][m]
            line(ax, xs, [d["clean_acc"] * 100] + [p["acc"] * 100 for p in d[a]], m, label=ax is axes[0])
        ax.set_xticks(xs, labels)
        ax.set_xlabel("L∞ budget ε  (×1/255)")
        ax.set_title(title, loc="left")
        pct_axis(ax)
    axes[0].set_ylabel("top-1 accuracy")
    legend_below(fig, axes[0])
    fig.savefig(f"{FIG}/whitebox.png")
    plt.close(fig)


def fig_transfer():
    """One heatmap per transfer config: rows = source (gradients), cols = target. Diagonal = white-box."""
    r = load("transfer")
    keys = r["configs"]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, axes = plt.subplots(1, len(keys), figsize=(5.0 * len(keys), 4.3))
    out = {}
    for ax, key in zip(np.atleast_1d(axes), keys):
        M = np.array([[r["pairs"][key][s][t]["asr"] * 100 for t in ORDER] for s in ORDER])
        out[key] = M
        ax.grid(False)
        ax.imshow(M, cmap=cmap, vmin=0, vmax=100)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center", fontsize=11.5,
                        color="white" if M[i, j] > 55 else INK, fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(4), [NAME[m] for m in ORDER], rotation=20)
        ax.set_yticks(range(4), [NAME[m] for m in ORDER] if ax is np.atleast_1d(axes)[0] else [])
        ax.set_xlabel("target model (black-box)")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.axhline(1.5, color="white", lw=4)
        ax.axvline(1.5, color="white", lw=4)
        a, e = key.split("@")
        ax.set_title(f"{a}-{r['steps']}, ε = {e}/255", loc="left")
    np.atleast_1d(axes)[0].set_ylabel("source model (gradients)")
    fig.savefig(f"{FIG}/transfer.png")
    plt.close(fig)
    return out


def fig_corruptions():
    r = load("corruptions")
    sev = r["severities"]
    names = {"gaussian_noise": "Gaussian noise", "gaussian_blur": "Gaussian blur",
             "contrast": "Contrast", "jpeg": "JPEG", "pixelate": "Pixelate"}
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.1), sharey=True)
    for ax, c in zip(axes, CORRUPTIONS):
        for m in ORDER:
            line(ax, [0] + sev, [r["clean"][m] * 100] + [v * 100 for v in r["corruptions"][c][m]], m,
                 label=ax is axes[0])
        ax.set_xticks([0] + sev, ["0"] + [str(s) for s in sev])
        ax.set_title(names[c], loc="left")
        ax.set_xlabel("severity")
        pct_axis(ax)
    axes[0].set_ylabel("top-1 accuracy")
    legend_below(fig, axes[0])
    fig.savefig(f"{FIG}/corruptions.png")
    plt.close(fig)


def fig_occlusion():
    r = load("occlusion")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for m in ORDER:
        line(axes[0], [f * 100 for f in r["drop"]], [v * 100 for v in r["patch_drop"][m]], m)
        line(axes[1], range(len(r["grids"])), [v * 100 for v in r["shuffle"][m]], m, label=False)
    axes[0].set_xticks([f * 100 for f in r["drop"]], [f"{f * 100:.0f}%" for f in r["drop"]])
    axes[0].set_xlabel("share of 16×16 patches blacked out")
    axes[0].set_title("Random PatchDrop (occlusion)", loc="left")
    axes[1].set_xticks(range(len(r["grids"])), ["none" if g == 1 else f"{g}×{g}" for g in r["grids"]])
    axes[1].set_xlabel("image cut into a grid of tiles, tiles shuffled")
    axes[1].set_title("Patch shuffle (global shape destroyed)", loc="left")
    for ax in axes:
        pct_axis(ax)
    axes[0].set_ylabel("top-1 accuracy")
    legend_below(fig, axes[0])
    fig.savefig(f"{FIG}/occlusion.png")
    plt.close(fig)


def fig_examples():
    """Strip of the perturbations used, on one evaluation image."""
    xu8, y, _ = load_eval_set()
    x = to_float(xu8[[60]])  # an English springer
    panels = [("clean", x[0]),
              ("Gaussian noise s3", CORRUPTIONS["gaussian_noise"](x, 3)[0]),
               ("Gaussian blur s3", CORRUPTIONS["gaussian_blur"](x, 3)[0]),
               ("Contrast s3", CORRUPTIONS["contrast"](x, 3)[0]),
               ("JPEG s5", CORRUPTIONS["jpeg"](x, 5)[0]),
               ("Pixelate s5", CORRUPTIONS["pixelate"](x, 5)[0]),
               ("PatchDrop 50%", patch_drop(x, 0.5)[0]),
               ("Shuffle 4×4", patch_shuffle(x, 4)[0])]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.0 * len(panels), 2.35))
    for ax, (t, img) in zip(axes, panels):
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.set_title(t, fontsize=10, fontweight="normal")
        ax.axis("off")
    fig.savefig("figures/perturbations.png")
    plt.close(fig)


def fig_adversarial(eps=1 / 255):
    """Clean image, amplified PGD perturbation (crafted on ConvNeXt-T), adversarial image, with
    the predictions of the attacked model and of Swin-T (black-box) on each."""
    from torchvision.models import get_weight

    from attacks import pgd
    from models import build, predict
    cats = get_weight("ResNet50_Weights.IMAGENET1K_V2").meta["categories"]
    dev = torch.device("cpu")
    src, tgt = build("convnext_t", dev), build("swin_t", dev)
    xu8, y, _ = load_eval_set()
    x = to_float(xu8)
    for i in range(50, 100):  # English springer images
        xi, yi = x[i:i + 1], y[i:i + 1]
        if predict(src, xi).item() != yi.item() or predict(tgt, xi).item() != yi.item():
            continue
        torch.manual_seed(0)
        xa = pgd(src, xi, yi, eps, steps=10)
        if predict(src, xa).item() != yi.item():
            break
    ps, pt = predict(src, xa).item(), predict(tgt, xa).item()
    delta = (xa - xi)[0]
    panels = [(xi[0], f"clean\nConvNeXt-T: {cats[yi.item()]} ✓\nSwin-T: {cats[yi.item()]} ✓"),
              ((delta / (2 * eps) + 0.5).clamp(0, 1), f"perturbation, ε = 1/255\n(amplified ×{0.5 / eps:.0f} to be visible)"),
              (xa[0], f"clean + perturbation\nConvNeXt-T: {cats[ps]} {'✓' if ps == yi.item() else '✗'}\n"
                      f"Swin-T: {cats[pt]} {'✓' if pt == yi.item() else '✗'}")]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.3), gridspec_kw={"wspace": 0.12})
    for ax, (img, t) in zip(axes, panels):
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.set_title(t, fontsize=9.5, fontweight="normal", loc="left", linespacing=1.4)
        ax.axis("off")
    fig.savefig("figures/adversarial_example.png")
    plt.close(fig)
    return {"index": i, "true": cats[yi.item()], "convnext_adv": cats[ps], "swin_adv": cats[pt]}


def summary_md():
    """All numbers behind the figures, as markdown tables (results/summary.md)."""
    L = ["# Results summary", ""]
    c = load("clean")
    L += [f"## Clean top-1 ({'top-1 class in the COCO category' if RES.endswith('coco') else '1000-way'}), n = {c[ORDER[0]]['n']} images", "",
          "| model | family | params (M) | GFLOPs | ImageNet top-1 (torchvision) | top-1 on our subset |",
          "|---|---|---|---|---|---|"]
    for m in ORDER:
        d = c[m]
        L.append(f"| {d['display']} | {d['family']} | {d['params_M']} | {d['gflops']} | "
                 f"{d['imagenet_top1']:.1f}% | {d['clean_acc'] * 100:.1f}% |")
    if os.path.exists(f"{RES}/whitebox.json"):
        w = load("whitebox")
        L += ["", f"## White-box accuracy under attack, n = {w['n']} (PGD: {w['steps']} steps)", "",
              "| model | attack | clean | " + " | ".join(f"ε={e}/255" for e in w["eps_255"]) + " |",
              "|---|---|---|" + "---|" * len(w["eps_255"])]
        for m in ORDER:
            for a in ["FGSM", "PGD"]:
                d = w["models"][m]
                L.append(f"| {NAME[m]} | {a} | {d['clean_acc'] * 100:.1f}% | "
                         + " | ".join(f"{p['acc'] * 100:.1f}%" for p in d[a]) + " |")
    if os.path.exists(f"{RES}/transfer.json"):
        t = load("transfer")
        for key in t["configs"]:
            L += ["", f"## Transfer ASR, {key}/255 (rows = source, cols = target), n = {t['n']}", "",
                  "| source \\ target | " + " | ".join(NAME[m] for m in ORDER) + " |",
                  "|---|" + "---|" * len(ORDER)]
            for s in ORDER:
                L.append(f"| {NAME[s]} | " + " | ".join(
                    f"{t['pairs'][key][s][g]['asr'] * 100:.1f}%" for g in ORDER) + " |")
    if os.path.exists(f"{RES}/corruptions.json"):
        r = load("corruptions")
        L += ["", f"## Corruptions: top-1 at severity 1..5, n = {r['n']}", "",
              "| corruption | model | clean | s1 | s2 | s3 | s4 | s5 | mean s1-5 |", "|---|---|---|---|---|---|---|---|---|"]
        for cn, by_m in r["corruptions"].items():
            for m in ORDER:
                v = by_m[m]
                L.append(f"| {cn} | {NAME[m]} | {r['clean'][m] * 100:.1f}% | "
                         + " | ".join(f"{a * 100:.1f}%" for a in v) + f" | {np.mean(v) * 100:.1f}% |")
        L += ["", "| model | mean corruption acc | relative to clean |", "|---|---|---|"]
        for m in ORDER:
            mc = np.mean([np.mean(r["corruptions"][cn][m]) for cn in r["corruptions"]])
            L.append(f"| {NAME[m]} | {mc * 100:.1f}% | {mc / r['clean'][m] * 100:.1f}% |")
    if os.path.exists(f"{RES}/occlusion.json"):
        o = load("occlusion")
        L += ["", f"## PatchDrop (share of 16x16 patches blacked out), n = {o['n']}", "",
              "| model | " + " | ".join(f"{f * 100:.0f}%" for f in o["drop"]) + " |",
              "|---|" + "---|" * len(o["drop"])]
        for m in ORDER:
            L.append(f"| {NAME[m]} | " + " | ".join(f"{a * 100:.1f}%" for a in o["patch_drop"][m]) + " |")
        L += ["", "## Patch shuffle (grid of tiles randomly permuted)", "",
              "| model | " + " | ".join(f"{g}x{g}" for g in o["grids"]) + " |", "|---|" + "---|" * len(o["grids"])]
        for m in ORDER:
            L.append(f"| {NAME[m]} | " + " | ".join(f"{a * 100:.1f}%" for a in o["shuffle"][m]) + " |")
    with open(f"{RES}/summary.md", "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    global RES, FIG
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["imagenette", "coco"], default="imagenette")
    args = ap.parse_args()
    figs = [fig_whitebox, fig_transfer, fig_corruptions, fig_occlusion, fig_examples, fig_adversarial]
    if args.dataset == "coco":  # the example figures are drawn from Imagenette images only
        RES, FIG = "results/coco", "figures/coco"
        figs = [fig_whitebox, fig_transfer, fig_corruptions, fig_occlusion]
    os.makedirs(FIG, exist_ok=True)
    summary_md()
    for f in figs:
        try:
            f()
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skip", f.__name__, e)


if __name__ == "__main__":
    main()
