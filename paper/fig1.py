"""Figure 1: held-out accuracy gain over option names, per dataset (a) and mean over the five datasets (b).

Reads only per-item score files in ../data (no API calls):
  names-only   data/<ds>/scores/names/heldout.npz
  one-line     data/<ds>/scores/oneline/heldout.npz
  optimizers   data/<ds>/runs/<m>/heldout.npz
Writes figs/fig1_gain_over_names.{pdf,png} and derived/fig1_paperV2_values.json.

Colour = which fields the optimizer may edit: bluish green = instruction + every description (ReAPO filled square,
FAPO open triangle); blue = instruction + the 2 options with most errors per step (GEPA, TextGrad, Trace; range
line); orange = instruction only (MIPROv2); grey diamond = the one-line descriptions every optimizer starts from.
Okabe-Ito #009E73, #0072B2, #E69F00 on white.

  python paper/fig1.py
"""
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

import common as K  # noqa: E402

ALL = "#009E73"       # edits instruction + all descriptions
TWO = "#0072B2"       # instruction + 2 options per step
TWO_RANGE = "#9CC3E4"
INSTR = "#E69F00"     # instruction only
SEED = "#858585"
INK = "#1A1A1A"
INK2 = "#5C5C5C"
GRID = "#E6E6E6"
ZERO = "#3A3A3A"

DSS = ["mtop", "b77", "clinc", "massive", "metatool"]
LABEL = {"mtop": "MTOP", "b77": "Banking77", "clinc": "CLINC150", "massive": "MASSIVE", "metatool": "MetaTool"}
DS_NOTE = {"metatool": "199 tools", "b77": "77 intents", "mtop": "113 intents", "massive": "60 intents",
           "clinc": "150 intents"}
TWO_STEP = ["gepa", "textgrad", "trace"]
METHODS = ["reapo", "fapo", "gepa", "textgrad", "trace", "mipro"]
RLABEL = {"textgrad": "TextGrad", "trace": "Trace", "gepa": "GEPA", "mipro": "MIPROv2", "reapo": "ReAPO",
          "fapo": "FAPO", "seed": "One-line descriptions"}
COLOR = {"reapo": ALL, "fapo": ALL, "gepa": TWO, "textgrad": TWO, "trace": TWO, "mipro": INSTR, "seed": SEED}

K.mpl_style(7.5)


def rounded_bar(ax, y, value, height, fc, ec="none", lw=0.0, radius_pt=2.0):
    """Horizontal bar from 0: square at the baseline, rounded data-end (as in make_fig1_main_v2.py)."""
    fig = ax.figure
    fig.canvas.draw()
    x0, y0 = ax.transData.transform((0, 0))
    x1, y1 = ax.transData.transform((1, 1))
    r_px = radius_pt * fig.dpi / 72
    rx = r_px / abs(x1 - x0)
    ry = min(r_px / abs(y1 - y0), height / 2)
    lo, hi = y - height / 2, y + height / 2
    t = np.linspace(0, np.pi / 2, 12)
    end = value - rx
    pts = [(0, lo), (end, lo)]
    pts += [(end + rx * np.sin(a), lo + ry - ry * np.cos(a)) for a in t]
    pts += [(end + rx * np.cos(a), hi - ry + ry * np.sin(a)) for a in t]
    pts += [(end, hi), (0, hi)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, joinstyle="round", zorder=3))


def correct_held(f, ds):
    """Correctness on the held-out items, in held-out order (names.npz may hold more items)."""
    z = np.load(f)
    pos = {int(i): k for k, i in enumerate(z["idx"])}
    pred = np.nan_to_num(z["z"], nan=-1e9).argmax(1)
    g = K.gold(ds)
    return np.array([pred[pos[int(i)]] == g[int(i)] for i in K.held(ds)])


def load():
    C = {}
    for ds in DSS:
        c = {"names": correct_held(K.ref_file(ds, "names", "heldout"), ds),
             "seed": correct_held(K.ref_file(ds, "oneline", "heldout"), ds)}
        for r in METHODS:
            f = K.run_file(ds, r, "heldout")
            if f.exists():
                c[r] = correct_held(f, ds)
        C[ds] = c
    return C


def main():
    C = load()
    acc = {d: {k: 100 * v.mean() for k, v in C[d].items()} for d in DSS}
    n_items = {d: int(len(C[d]["names"])) for d in DSS}
    gain = {d: {k: acc[d][k] - acc[d]["names"] for k in acc[d] if k != "names"} for d in DSS}
    full = [m for m in METHODS + ["seed"] if all(m in gain[d] for d in DSS)]
    missing = {m: [LABEL[d] for d in DSS if m not in gain[d]] for m in METHODS}
    mean = {m: float(np.mean([gain[d][m] for d in DSS])) for m in full}

    K.DERIVED.mkdir(parents=True, exist_ok=True)
    (K.DERIVED / "fig1_paperV2_values.json").write_text(json.dumps(
        {"accuracy": acc, "gain_over_names": gain, "mean_gain_five_datasets": mean, "heldout_items": n_items,
         "missing": missing}, indent=1), encoding="utf-8")

    best = {d: max(gain[d][m] for m in METHODS if m in gain[d]) for d in DSS}
    order = sorted(DSS, key=lambda k: best[k], reverse=True)

    fig = plt.figure(figsize=(5.5, 2.65), dpi=300)
    ax = fig.add_axes([0.20, 0.15, 0.415, 0.61])
    bx = fig.add_axes([0.765, 0.15, 0.165, 0.61])

    # ---------- (a) per-dataset gain over names ----------
    n = len(order)
    ys = list(range(n))[::-1]
    for y, k in zip(ys, order):
        g = gain[k]
        tw = [g[m] for m in TWO_STEP if m in g]
        ax.plot([min(tw), max(tw)], [y, y], color=TWO_RANGE, lw=2.2, solid_capstyle="round", zorder=2)
        ax.scatter(tw, [y] * len(tw), s=16, color=TWO, edgecolor="white", linewidth=0.8, zorder=4)
        ax.scatter([g["seed"]], [y], s=22, marker="D", facecolor="white", edgecolor=SEED, linewidth=1.0, zorder=4)
        if "mipro" in g:
            ax.scatter([g["mipro"]], [y], s=20, marker="v", color=INSTR, edgecolor="white", linewidth=0.8,
                       zorder=5)
        if "reapo" in g:
            ax.scatter([g["reapo"]], [y], s=40, marker="s", color=ALL, edgecolor="white", linewidth=1.0, zorder=6)
        if "fapo" in g:
            ax.scatter([g["fapo"]], [y], s=30, marker="^", facecolor="none", edgecolor=ALL, linewidth=1.2,
                       zorder=7)   # hollow and on top, so it never hides a dot it overlaps
        ax.text(best[k] + 0.6, y, f"{best[k]:+.1f}".replace("-", "−"), va="center", ha="left",
                fontsize=7.5, fontweight="bold", color=INK, zorder=7)
        ax.text(-0.025, y + 0.14, LABEL[k], ha="right", va="center", fontsize=7.5, color=INK,
                transform=ax.get_yaxis_transform())
        ax.text(-0.025, y - 0.24, f"{DS_NOTE[k]} · names {acc[k]['names']:.1f}%", ha="right",
                va="center", fontsize=6.2, color=INK2, transform=ax.get_yaxis_transform())

    ax.axvline(0, color=ZERO, lw=0.8, zorder=1)
    ax.text(0.3, n - 0.5, "option names only", ha="left", va="bottom", fontsize=6.2, color=INK2)
    hi = max(best.values())
    lo = min(min(gain[d].values()) for d in DSS)
    ax.set_xlim(min(-1.5, lo - 0.8), hi + 3.2)
    ax.set_ylim(-0.7, n - 0.45)
    ticks = [t for t in [0, 5, 10, 15, 20] if t <= hi + 3]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0"] + [f"+{t}" for t in ticks[1:]])
    ax.set_yticks([])
    ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Held-out accuracy gain over option names (points)", fontsize=7, color=INK2, labelpad=3)

    # ---------- (b) mean gain over the five datasets ----------
    rows = sorted([m for m in full if m != "seed"], key=lambda m: -mean[m]) + ["seed"]
    style = {"fapo": ("white", ALL, 1.1)}
    top = max(mean.values())
    bx.set_xlim(0, top * 1.32)
    bx.set_ylim(-0.6, len(rows) - 0.4)
    yb = list(range(len(rows)))[::-1]
    for y, m in zip(yb, rows):
        fc, ec, lw = style.get(m, (COLOR[m], "none", 0))
        rounded_bar(bx, y, mean[m], 0.56, fc, ec, lw)
        bx.text(max(mean[m], mean["seed"]) + top * 0.03, y, f"+{mean[m]:.1f}", va="center", ha="left",
                fontsize=7.5, fontweight="bold" if m == rows[0] else "normal", color=INK)
    bx.plot([mean["seed"]] * 2, [-0.55, len(rows) - 0.75], color=INK, lw=0.7, zorder=4)
    bx.text(mean["seed"], len(rows) - 0.72, "one-line descriptions", ha="center", va="bottom", fontsize=6.2,
            color=INK2)
    bx.set_yticks(yb)
    bx.set_yticklabels([RLABEL[m] for m in rows], fontsize=7)
    bt = [t for t in (0, 4, 8, 12) if t <= top * 1.32]
    bx.set_xticks(bt)
    bx.set_xticklabels(["0"] + [f"+{t}" for t in bt[1:]])
    bx.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    bx.set_axisbelow(True)
    for sp in ["top", "right", "left"]:
        bx.spines[sp].set_visible(False)
    bx.set_xlabel("Mean gain (points)", fontsize=7, color=INK2, labelpad=3)
    left_out = [RLABEL[m] for m in METHODS if m not in full]
    if left_out:
        fig.text(0.995, 0.005, f"Bars only for methods scored on all five datasets ({', '.join(left_out)}: "
                 "pending).", ha="right", va="bottom", fontsize=5.6, color=INK2, style="italic")

    # ---------- titles and legend ----------
    fig.text(0.01, 0.965, "(a)", fontsize=8, fontweight="bold", color=INK, va="top")
    fig.text(0.045, 0.965, "Gain over option names, per dataset", fontsize=8, color=INK, va="top")
    fig.text(0.645, 0.965, "(b)", fontsize=8, fontweight="bold", color=INK, va="top")
    fig.text(0.68, 0.965, "Mean over five datasets", fontsize=8, color=INK, va="top")

    handles = [
        Line2D([], [], marker="s", ls="none", ms=5.5, mfc=ALL, mec="white", label="ReAPO"),
        Line2D([], [], marker="^", ls="none", ms=5.0, mfc="white", mec=ALL, mew=1.2,
               label="FAPO" + (f" (not run on {', '.join(missing['fapo'])})" if missing["fapo"] else "")),
        Line2D([], [], marker="o", ls="-", lw=2.2, color=TWO_RANGE, ms=4.5, mfc=TWO, mec="white",
               label="GEPA, TextGrad, Trace"),
        Line2D([], [], marker="v", ls="none", ms=4.8, mfc=INSTR, mec="white", label="MIPROv2"),
        Line2D([], [], marker="D", ls="none", ms=4.5, mfc="white", mec=SEED, label="One-line descriptions"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.915), ncol=len(handles),
               frameon=False, fontsize=6.4, handlelength=1.3, columnspacing=0.9, handletextpad=0.35)
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
    parts = [("Colour shows what the optimizer may edit:  ", INK2, "normal"),
             ("instruction + every description", ALL, "bold"), ("   ·   ", INK2, "normal"),
             ("instruction + 2 options per step", TWO, "bold"), ("   ·   ", INK2, "normal"),
             ("instruction only", "#B07800", "bold")]
    key = HPacker(children=[TextArea(t, textprops=dict(fontsize=6.0, color=c, fontweight=w))
                            for t, c, w in parts], align="baseline", pad=0, sep=0)
    fig.add_artist(AnchoredOffsetbox(loc="upper left", child=key, frameon=False, pad=0, borderpad=0,
                                     bbox_to_anchor=(0.012, 0.845), bbox_transform=fig.transFigure))

    K.FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(K.FIGS / "fig1_gain_over_names.pdf")
    fig.savefig(K.FIGS / "fig1_gain_over_names.png", dpi=300)
    print("wrote", K.FIGS / "fig1_gain_over_names.pdf")
    for d in DSS:
        print(d, n_items[d], {k: round(v, 2) for k, v in gain[d].items()})
    print("mean", {k: round(v, 2) for k, v in mean.items()})


if __name__ == "__main__":
    main()
