"""The paper's statistics: accuracies, paired tests and bootstrap intervals. Writes derived/paperV2_stats.json.

Reads only the per-item score files in ../data; no API calls. Every test is an exact two-sided McNemar test on
paired per-item correctness, with Holm's correction within each family; 95% intervals come from a paired bootstrap
(2,000 resamples, seed 20261213) with items resampled within each dataset.

  held-out    data/<ds>/runs/<m>/heldout.npz; one-line = data/<ds>/scores/oneline/heldout.npz; names likewise
  fresh       data/<ds>/runs/<m>/fresh.npz; one-line fresh = data/<ds>/scores/oneline/fresh.npz (CLINC150,
              MetaTool) or, where MIPROv2 returned the one-line set unchanged (checked here), MIPROv2's fresh file
  transfer    data/<ds>/scores/transfer/<gemini|pplx13>/<set>.npz (held-out items; refused items dropped pairwise)

  python paper/stats.py
"""
import json
from math import comb

import numpy as np

import common as K

DSS, METHODS = K.DSS, K.METHODS
B = 2000
RNG = 20261213


def mcnemar2(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(rows, key="p"):
    order = sorted(range(len(rows)), key=lambda i: rows[i][key])
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, rows[i][key] * (len(rows) - r)))
        rows[i]["p_holm"] = run
    return rows


def paired(pairs, rng):
    """pairs: list of (a, b) bool arrays per dataset. a minus b, points."""
    n = sum(len(a) for a, _ in pairs)
    b = int(sum((a & ~x).sum() for a, x in pairs))
    c = int(sum((~a & x).sum() for a, x in pairs))
    d = [(a.astype(float) - x.astype(float)) for a, x in pairs]
    boots = np.empty(B)
    for k in range(B):
        boots[k] = sum(v[rng.integers(0, len(v), len(v))].sum() for v in d) / n
    lo, hi = np.percentile(100 * boots, [2.5, 97.5])
    return dict(diff=100 * (b - c) / n, lo=float(lo), hi=float(hi), b=b, c=c, n=n, p=mcnemar2(b, c))


def main():
    rng = np.random.default_rng(RNG)
    S = {}
    # ---------------- held-out
    H = {}
    for ds in DSS:
        g, idx = K.gold(ds), K.held(ds)
        H[ds] = {"names": K.correct_on(K.ref_file(ds, "names", "heldout"), g, idx)[0],
                 "oneline": K.correct_on(K.ref_file(ds, "oneline", "heldout"), g, idx)[0]}
        for m in METHODS:
            H[ds][m] = K.correct_on(K.run_file(ds, m, "heldout"), g, idx)[0]
    S["heldout_acc"] = {ds: {k: round(100 * v.mean(), 2) for k, v in H[ds].items()} for ds in DSS}
    S["heldout_n"] = {ds: int(len(H[ds]["names"])) for ds in DSS}

    fam = [dict(method=m, **paired([(H[d][m], H[d]["oneline"]) for d in DSS], rng)) for m in METHODS]
    S["vs_oneline_heldout_pooled"] = holm(fam)
    S["oneline_vs_names_heldout_pooled"] = paired([(H[d]["oneline"], H[d]["names"]) for d in DSS], rng)
    fam = [dict(method=m, **paired([(H[d]["reapo"], H[d][m]) for d in DSS], rng)) for m in METHODS if m != "reapo"]
    S["reapo_vs_others_heldout_pooled"] = holm(fam)
    # per dataset, each method vs the one-line start and vs names (CIs for the gain figure)
    S["per_dataset"] = {ds: {m: {"vs_oneline": paired([(H[ds][m], H[ds]["oneline"])], rng),
                                 "vs_names": paired([(H[ds][m], H[ds]["names"])], rng)}
                             for m in METHODS + ["oneline"]} for ds in DSS}
    for ds in DSS:
        S["per_dataset"][ds]["oneline"].pop("vs_oneline")

    # ---------------- fresh
    FR, src = {}, {}
    for ds in DSS:
        g, fidx = K.gold(ds, fresh=True), K.fresh_ids(ds)
        FR[ds] = {}
        for m in METHODS:
            f = K.run_file(ds, m, "fresh")
            if f.exists():
                FR[ds][m] = K.correct_on(f, g, fidx)[0]
        own, nm = K.ref_file(ds, "oneline", "fresh"), K.ref_file(ds, "names", "fresh")
        if nm.exists():
            FR[ds]["names"] = K.correct_on(nm, g, fidx)[0]
        if own.exists():
            FR[ds]["oneline"], src[ds] = K.correct_on(own, g, fidx)[0], "own file"
        else:
            r = K.result(ds, "mipro")
            same = r["descriptions"] == K.oneline(ds) and r.get("instruction") in (None, K.card(ds)["instruction"])
            if same and "mipro" in FR[ds]:
                FR[ds]["oneline"], src[ds] = FR[ds]["mipro"], "MIPROv2 returned the one-line set unchanged"
            else:
                src[ds] = "not scored"
    S["fresh_acc"] = {ds: {k: round(100 * v.mean(), 2) for k, v in FR[ds].items()} for ds in DSS}
    S["fresh_oneline_source"] = src
    fam = []
    for m in METHODS:
        dd = [d for d in DSS if m in FR[d] and "oneline" in FR[d]]
        if dd:
            fam.append(dict(method=m, datasets=dd, **paired([(FR[d][m], FR[d]["oneline"]) for d in dd], rng)))
    S["vs_oneline_fresh_pooled"] = holm(fam)

    # ---------------- transfer (Jev-optimized sets scored unchanged on other decision models)
    T = {}
    for tgt in ["gemini", "pplx13"]:
        Cc, acc = {}, {}
        for ds in DSS:
            g, idx = K.gold(ds), K.held(ds)
            Cc[ds] = {s: K.correct_on(K.transfer_file(tgt, ds, s), g, idx)
                      for s in ["names", "oneline", "textgrad", "reapo", "fapo"]}
            acc[ds] = {s: round(100 * v[0][v[1]].mean(), 2) for s, v in Cc[ds].items()}

        def pair(a, b):
            out = []
            for d in DSS:
                (xa, oa), (xb, ob) = Cc[d][a], Cc[d][b]
                k = oa & ob
                out.append((xa[k], xb[k]))
            return out
        fam = [dict(method=m, **paired(pair(m, "oneline"), rng)) for m in ["textgrad", "fapo", "reapo"]]
        T[tgt] = {"acc": acc,
                  "mean_gain_over_names": {s: round(float(np.mean([acc[d][s] - acc[d]["names"] for d in DSS])), 2)
                                           for s in ["oneline", "textgrad", "reapo", "fapo"]},
                  "oneline_vs_names": paired(pair("oneline", "names"), rng),
                  "vs_oneline": holm(fam)}
    S["transfer"] = T
    # ---------------- Banking77 second batch (four more optimizers), vs the one-line start
    g, idx = K.gold("b77"), K.held("b77")
    gf, fidx = K.gold("b77", fresh=True), K.fresh_ids("b77")
    one_h, one_f = H["b77"]["oneline"], FR["b77"]["oneline"]
    fam = []
    for m in ["protegi", "evoprompt", "sammo", "gepa2026"]:
        h = K.correct_on(K.run_file("b77", m, "heldout"), g, idx)[0]
        f = K.correct_on(K.run_file("b77", m, "fresh"), gf, fidx)[0]
        fam.append(dict(method=m, heldout=round(100 * h.mean(), 2), fresh=round(100 * f.mean(), 2),
                        held_vs_oneline=paired([(h, one_h)], rng), fresh_vs_oneline=paired([(f, one_f)], rng)))
    S["b77_batch2"] = fam
    S["settings"] = {"bootstrap": B, "seed": RNG, "test": "exact two-sided McNemar, Holm within family"}

    K.DERIVED.mkdir(parents=True, exist_ok=True)
    (K.DERIVED / "paperV2_stats.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    print(json.dumps({k: S[k] for k in ["heldout_acc", "fresh_acc", "fresh_oneline_source"]}, indent=0))


if __name__ == "__main__":
    main()
