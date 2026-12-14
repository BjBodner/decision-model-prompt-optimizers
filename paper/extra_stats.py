"""The paper's remaining numbers that are not in stats.py: Brier scores (Table 2), the per-dataset transfer table,
log-loss, MetaTool top-5/10, MASSIVE cross-lingual transfer, the budget ranges (Table 7) and the counts in Figure 2D.
Writes derived/extra_stats.json. Reads only ../data; no API calls.

  Brier     mean over items of sum_k (p_k - 1[k=y])^2, p = softmax of the stored logits (refused rows: -1e9)
  log-loss  mean of -log(max(p_y, 1e-12))
  top-k     share of items whose gold option is among the k most probable, ranked by numpy's default argsort of
            the negated logits (ties fall wherever that sort puts them, as in the paper's Table 8);
            "topK_ties_lost" counts every tie against the gold option

  python paper/extra_stats.py
"""
import json

import numpy as np

import common as K

SETS = ["names", "oneline"] + K.METHODS


def files(ds):
    f = {"names": K.ref_file(ds, "names", "heldout"), "oneline": K.ref_file(ds, "oneline", "heldout")}
    f.update({m: K.run_file(ds, m, "heldout") for m in K.METHODS})
    return f


def gold_vec(ds, idx, fresh=False):
    g = K.gold(ds, fresh)
    return np.array([g[int(i)] for i in idx])


def scores(f, ds, idx):
    P = K.probs_on(f, idx)
    y = gold_vec(ds, idx)
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1
    py = P[np.arange(len(y)), y]
    return dict(acc=round(100 * float((P.argmax(1) == y).mean()), 2),
                brier=round(float(((P - Y) ** 2).sum(1).mean()), 4),
                logloss=round(float(-np.log(np.clip(py, 1e-12, 1)).mean()), 4)), P, y


def topk(Z, y, k):
    zy = Z[np.arange(len(y)), y][:, None]
    above, tied = (Z > zy).sum(1), ((Z == zy).sum(1) - 1)
    order = np.argsort(-Z, 1)
    return (round(100 * float((order[:, :k] == y[:, None]).any(1).mean()), 2),
            round(100 * float((above + tied < k).mean()), 2))


def logits_on(f, idx):
    z = np.load(f)
    pos = {int(i): k for k, i in enumerate(z["idx"])}
    return np.nan_to_num(z["z"][[pos[int(i)] for i in idx]], nan=-1e9, neginf=-1e9)


def main():
    out = {"heldout": {}, "metatool_topk": {}, "transfer_per_dataset": {}, "crosslingual": {}, "budget": {}}
    for ds in K.DSS:
        idx = K.held(ds)
        out["heldout"][ds] = {}
        for s, f in files(ds).items():
            r, P, y = scores(f, ds, idx)
            out["heldout"][ds][s] = r
            if ds == "metatool" and s in ("names", "oneline", "gepa", "textgrad", "fapo", "reapo"):
                Z = logits_on(f, idx)
                t5, t5l = topk(Z, y, 5)
                t10, t10l = topk(Z, y, 10)
                out["metatool_topk"][s] = dict(top5=t5, top10=t10, top5_ties_lost=t5l, top10_ties_lost=t10l)
    # transfer: accuracy on non-refused items, per dataset
    for tgt in ["gemini", "pplx13"]:
        out["transfer_per_dataset"][tgt] = {}
        for ds in K.DSS:
            g, idx = K.gold(ds), K.held(ds)
            row = {}
            for s in ["names", "oneline", "textgrad", "fapo", "reapo"]:
                ok, good = K.correct_on(K.transfer_file(tgt, ds, s), g, idx)
                row[s] = round(100 * float(ok[good].mean()), 2)
            out["transfer_per_dataset"][tgt][ds] = row
    # Jev reference for the transfer table: mean gain over names on Jev, five datasets
    H = K.jread(K.DERIVED / "paperV2_stats.json")["heldout_acc"] if (K.DERIVED / "paperV2_stats.json").exists() else None
    if H:
        out["transfer_jev_mean_gain_over_names"] = {
            s: round(float(np.mean([H[d][s] - H[d]["names"] for d in K.DSS])), 2)
            for s in ["oneline", "textgrad", "fapo", "reapo"]}
    # MASSIVE: English-optimized sets scored on Swahili and Amharic inputs (same held-out ids)
    g, idx = K.gold("massive"), K.held("massive")
    for loc in ["sw-KE", "am-ET"]:
        d = K.DATA / "massive" / "scores" / "crosslingual" / loc
        out["crosslingual"][loc] = {f.stem: round(100 * float(K.correct_on(f, g, idx)[0].mean()), 2)
                                    for f in sorted(d.glob("*.npz"))}
    # Table 7: per-run search spend ranges over the five datasets
    C = K.jread(K.DATA / "costs.json")["runs"]
    for m, per in C.items():
        rng = {}
        for k in ["billed_usd", "opt_llm_usd", "opt_llm_messages"]:
            v = [per[d][k] for d in per if per[d].get(k) is not None]
            if v:
                rng[k] = [round(min(v), 2), round(max(v), 2)]
        out["budget"][m] = rng
    # Figure 2D: MetaTool held-out items whose gold tool is FinanceTool or blockatlas, one-line start vs ReAPO
    names = K.card("metatool")["names"]
    pair = {names.index("FinanceTool"), names.index("blockatlas")}
    g, idx = K.gold("metatool"), K.held("metatool")
    sel = [i for i in idx if g[i] in pair]
    a = K.correct_on(K.ref_file("metatool", "oneline", "heldout"), g, sel)[0]
    b = K.correct_on(K.run_file("metatool", "reapo", "heldout"), g, sel)[0]
    out["fig2_panel_d"] = dict(items=len(sel), oneline_correct=int(a.sum()), reapo_correct=int(b.sum()),
                               fixed=int((b & ~a).sum()), broken=int((a & ~b).sum()),
                               heldout_acc_oneline=out["heldout"]["metatool"]["oneline"]["acc"],
                               heldout_acc_reapo=out["heldout"]["metatool"]["reapo"]["acc"])
    K.DERIVED.mkdir(parents=True, exist_ok=True)
    (K.DERIVED / "extra_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["metatool_topk", "crosslingual", "fig2_panel_d"]}, indent=1))
    print("transfer_jev_mean_gain_over_names", out.get("transfer_jev_mean_gain_over_names"))
    print("brier", {ds: {s: r["brier"] for s, r in out["heldout"][ds].items()} for ds in K.DSS})
    print("clinc logloss", {s: out["heldout"]["clinc"][s]["logloss"] for s in ("names", "oneline")})


if __name__ == "__main__":
    main()
