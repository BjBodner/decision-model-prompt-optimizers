"""Figures 3-5 and the edit counts. Reads derived/paperV2_stats.json (run paper/stats.py first) and the final sets
in ../data; no API calls. Writes figs/fig3_gain_over_start, figs/fig4_edits_vs_gain, figs/fig5_fresh ({pdf,png}) and
derived/edits.json.

Colour = which fields the optimizer may edit, as in Figures 1 and 2 (Okabe-Ito): #009E73 instruction + every
description (ReAPO, FAPO); #0072B2 instruction + 2 options per step (GEPA, TextGrad, Trace); #E69F00 instruction only
(MIPROv2); grey: names / one-line descriptions.

  python paper/figs.py
"""
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import common as K  # noqa: E402

FIGS = K.FIGS
S = json.loads((K.DERIVED / "paperV2_stats.json").read_text(encoding="utf-8"))

ALL, TWO, INSTR, GREY = "#009E73", "#0072B2", "#E69F00", "#858585"
INK, INK2, GRID, ZERO = "#1A1A1A", "#5C5C5C", "#E6E6E6", "#3A3A3A"
DSS = ["mtop", "b77", "clinc", "massive", "metatool"]
LABEL = {"mtop": "MTOP", "b77": "Banking77", "clinc": "CLINC150", "massive": "MASSIVE", "metatool": "MetaTool"}
OPTS = {"mtop": 113, "b77": 77, "clinc": 150, "massive": 60, "metatool": 199}
ORDER = ["reapo", "fapo", "textgrad", "trace", "gepa", "mipro"]
RL = {"reapo": "ReAPO", "fapo": "FAPO", "textgrad": "TextGrad", "trace": "Trace", "gepa": "GEPA", "mipro": "MIPROv2",
      "oneline": "One-line", "names": "Names"}
COL = {"reapo": ALL, "fapo": ALL, "textgrad": TWO, "trace": TWO, "gepa": TWO, "mipro": INSTR, "oneline": GREY,
       "names": GREY}
MK = {"reapo": "s", "fapo": "^", "textgrad": "o", "trace": "D", "gepa": "v", "mipro": "P", "oneline": "d",
      "names": "o"}

K.mpl_style(7.0)


def clean(ax):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png", dpi=300)
    print("wrote", FIGS / f"{name}.pdf")


def fig3():
    """Held-out gain over the one-line start, per dataset and pooled, 95% paired-bootstrap CIs."""
    panels = DSS + ["pooled"]
    fig, axes = plt.subplots(1, 6, figsize=(5.5, 1.95), dpi=300, sharey=True,
                             gridspec_kw=dict(left=0.095, right=0.99, top=0.83, bottom=0.2, wspace=0.12))
    pooled = {r["method"]: r for r in S["vs_oneline_heldout_pooled"]}
    ys = list(range(len(ORDER)))[::-1]
    for ax, p in zip(axes, panels):
        rows = {m: (pooled[m] if p == "pooled" else S["per_dataset"][p][m]["vs_oneline"]) for m in ORDER}
        lo = min(r["lo"] for r in rows.values())
        hi = max(r["hi"] for r in rows.values())
        for y, m in zip(ys, ORDER):
            r = rows[m]
            ax.plot([r["lo"], r["hi"]], [y, y], color=COL[m], lw=1.2, alpha=0.55, solid_capstyle="round", zorder=2)
            filled = m != "fapo"
            ax.scatter([r["diff"]], [y], s=18, marker=MK[m], facecolor=COL[m] if filled else "white",
                       edgecolor=COL[m] if not filled else "white", linewidth=1.0 if not filled else 0.6, zorder=3)
        ax.axvline(0, color=ZERO, lw=0.7, zorder=1)
        pad = 0.08 * (hi - lo + 1)
        ax.set_xlim(min(-1.0, lo - pad), hi + pad)
        clean(ax)
        ax.set_title(("Pooled (5,035)" if p == "pooled" else LABEL[p]), fontsize=7.2, color=INK,
                     fontweight="bold" if p == "pooled" else "normal", pad=3)
        ax.tick_params(axis="x", labelsize=6.2)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([RL[m] for m in ORDER], fontsize=6.8)
    fig.text(0.54, 0.035, "Held-out accuracy gain over the one-line descriptions (points), 95% CI",
             ha="center", fontsize=6.8, color=INK2)
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
    parts = [("Colour shows what the optimizer may edit:  ", INK2, "normal"),
             ("instruction + every description", ALL, "bold"), ("   ·   ", INK2, "normal"),
             ("instruction + 2 options per step", TWO, "bold"), ("   ·   ", INK2, "normal"),
             ("instruction only", "#B07800", "bold")]
    key = HPacker(children=[TextArea(t, textprops=dict(fontsize=6.0, color=c, fontweight=w))
                            for t, c, w in parts], align="baseline", pad=0, sep=0)
    fig.add_artist(AnchoredOffsetbox(loc="upper left", child=key, frameon=False, pad=0, borderpad=0,
                                     bbox_to_anchor=(0.01, 0.99), bbox_transform=fig.transFigure))
    save(fig, "fig3_gain_over_start")


def edits():
    out = {}
    for ds in DSS:
        card = K.card(ds)
        sd = K.oneline(ds)
        out[ds] = {}
        for m in ORDER:
            r = K.result(ds, m)
            d = r["descriptions"]
            out[ds][m] = {"descriptions_changed": sum(1 for n in card["names"]
                                                      if " ".join(str(d.get(n, "")).split()) != " ".join(sd[n].split())),
                          "instruction_changed": bool(r.get("instruction", card["instruction"]) != card["instruction"])}
    out["mean_share_changed_pct"] = {m: round(float(np.mean([100 * out[d][m]["descriptions_changed"] / OPTS[d]
                                                             for d in DSS])), 1) for m in ORDER}
    (K.DERIVED / "edits.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def fig4(E):
    """Share of descriptions changed vs held-out gain over the one-line start; one point per run."""
    fig = plt.figure(figsize=(5.5, 2.3), dpi=300)
    ax = fig.add_axes([0.085, 0.17, 0.6, 0.76])
    for m in ORDER:
        xs = [100 * E[d][m]["descriptions_changed"] / OPTS[d] for d in DSS]
        ys = [S["per_dataset"][d][m]["vs_oneline"]["diff"] for d in DSS]
        filled = m != "fapo"
        ax.scatter(xs, ys, s=24, marker=MK[m], facecolor=COL[m] if filled else "white",
                   edgecolor="white" if filled else COL[m], linewidth=0.6 if filled else 1.1, zorder=3, label=RL[m])
        for d, x, y in zip(DSS, xs, ys):
            if d == "metatool" and m in ("reapo", "fapo"):  # noqa: E501
                ax.annotate("MetaTool", (x, y), xytext=(4, 0), textcoords="offset points", fontsize=5.8,
                            color=INK2, va="center")
    ax.axhline(0, color=ZERO, lw=0.7, zorder=1)
    ax.set_xlabel("Descriptions changed from the one-line start (% of options)", fontsize=6.8, color=INK2)
    ax.set_ylabel("Held-out gain over the start (points)", fontsize=6.8, color=INK2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=6.2, handletextpad=0.3, ncol=2, columnspacing=0.8)
    # right: mean share changed vs mean gain
    bx = fig.add_axes([0.76, 0.17, 0.225, 0.76])
    for m in ORDER:
        x = np.mean([100 * E[d][m]["descriptions_changed"] / OPTS[d] for d in DSS])
        y = np.mean([S["per_dataset"][d][m]["vs_oneline"]["diff"] for d in DSS])
        filled = m != "fapo"
        bx.scatter([x], [y], s=30, marker=MK[m], facecolor=COL[m] if filled else "white",
                   edgecolor="white" if filled else COL[m], linewidth=0.6 if filled else 1.1, zorder=3)
        bx.annotate(RL[m], (x, y), xytext={"trace": (-2, 8), "gepa": (4, -5)}.get(m, (4, -1)), textcoords="offset points", fontsize=5.8, ha="right" if m == "trace" else "left",
                    color=INK, va="center")
    bx.set_xlim(-3, 72)
    bx.set_ylim(-0.6, 6.3)
    bx.set_title("Mean over five datasets", fontsize=6.8, color=INK, pad=3)
    bx.set_xlabel("% changed", fontsize=6.8, color=INK2)
    bx.spines["top"].set_visible(False)
    bx.spines["right"].set_visible(False)
    bx.grid(True, color=GRID, lw=0.6, zorder=0)
    bx.set_axisbelow(True)
    save(fig, "fig4_edits_vs_gain")


def fig5():
    """Held-out (filled) and fresh (hollow) accuracy per method and dataset."""
    rows = ["names", "oneline", "mipro", "gepa", "trace", "textgrad", "fapo", "reapo"]
    fig, axes = plt.subplots(1, 5, figsize=(5.5, 2.0), dpi=300, sharey=True,
                             gridspec_kw=dict(left=0.09, right=0.99, top=0.86, bottom=0.17, wspace=0.14))
    ys = list(range(len(rows)))[::-1]
    for ax, d in zip(axes, DSS):
        h, f = S["heldout_acc"][d], S["fresh_acc"][d]
        vals = []
        for y, m in zip(ys, rows):
            ax.scatter([h[m]], [y], s=16, color=COL[m], edgecolor="white", linewidth=0.5, zorder=3)
            vals.append(h[m])
            if m in f:
                ax.scatter([f[m]], [y], s=16, facecolor="white", edgecolor=COL[m], linewidth=0.9, zorder=4)
                ax.plot([h[m], f[m]], [y, y], color=COL[m], lw=0.6, alpha=0.6, zorder=2)
                vals.append(f[m])
        clean(ax)
        lo, hi = min(vals), max(vals)
        ax.set_xlim(lo - 0.12 * (hi - lo) - 0.3, hi + 0.12 * (hi - lo) + 0.3)
        ax.set_title(LABEL[d], fontsize=7.2, color=INK, pad=3)
        ax.tick_params(axis="x", labelsize=6.2)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([RL[m] for m in rows], fontsize=6.6)
    fig.text(0.54, 0.03, "Accuracy (%): held-out (filled), fresh (hollow)", ha="center", fontsize=6.8, color=INK2)
    save(fig, "fig5_fresh")


if __name__ == "__main__":
    E = edits()
    fig3()
    fig4(E)
    fig5()
