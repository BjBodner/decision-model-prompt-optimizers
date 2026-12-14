"""Check that the paper scripts reproduce the paper's derived numbers.

Part 1 compares every number in derived/<file>.json (written by stats.py, rule_counts.py, figs.py, fig1.py) with the
copy in reference/<file>.json (the files the paper's tables and figures were built from). Numbers must agree to 1e-9;
keys must match.
Part 2 compares derived/extra_stats.json (extra_stats.py) with the numbers as printed in the paper
(reference/paper_text_values.json), to half a unit of the last printed digit, and lists every mismatch.
Exit code 1 on any difference in part 1 or part 2.

  python paper/stats.py && python paper/rule_counts.py && python paper/fig1.py && python paper/figs.py
  python paper/extra_stats.py && python paper/check_reproduce.py
"""
import json
import sys

import common as K

FILES = ["paperV2_stats.json", "rule_counts.json", "edits.json", "fig1_paperV2_values.json"]


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'reference' if k in b else 'derived'}")
            else:
                walk(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if abs(float(a) - float(b)) > 1e-9:
            out.append(f"{path}: {a} vs reference {b}")
    elif a != b:
        out.append(f"{path}: {a!r} vs reference {b!r}")
    return out


def count(x):
    if isinstance(x, dict):
        return sum(count(v) for v in x.values())
    if isinstance(x, list):
        return sum(count(v) for v in x)
    return 1 if isinstance(x, (int, float)) and not isinstance(x, bool) else 0


def close(x, printed):
    """x rounds to the printed value (half a unit of its last digit)."""
    t = repr(float(printed))
    d = len(t.split(".")[1]) if "." in t and not t.endswith(".0") else 0
    return abs(float(x) - float(printed)) <= 0.5 * 10 ** -d + 1e-9


def printed_checks():
    E, P = K.jread(K.DERIVED / "extra_stats.json"), K.jread(K.HERE / "reference" / "paper_text_values.json")
    rows = []  # (what, derived, printed)
    for ds, r in P["table2_brier"].items():
        rows += [(f"Table 2 Brier {ds} {m}", E["heldout"][ds][m]["brier"], v) for m, v in r.items()]
    for t, d in P["table6_transfer_per_dataset"].items():
        for ds, r in d.items():
            rows += [(f"Table 6 {t} {ds} {s}", E["transfer_per_dataset"][t][ds][s], v) for s, v in r.items()]
    for s, (t5, t10) in P["table8_metatool_topk"].items():
        rows += [(f"Table 8 top-5 {s}", E["metatool_topk"][s]["top5"], t5),
                 (f"Table 8 top-10 {s}", E["metatool_topk"][s]["top10"], t10)]
    rows += [(f"log-loss CLINC150 {s}", E["heldout"]["clinc"][s]["logloss"], v) for s, v in P["logloss_clinc"].items()]
    for loc, r in P["crosslingual"].items():
        x = E["crosslingual"][loc]
        lib = [x[m] for m in ("mipro", "gepa", "trace", "textgrad")]
        rows += [(f"MASSIVE {loc} names", x["names"], r["names"]), (f"MASSIVE {loc} one-line", x["oneline"], r["oneline"]),
                 (f"MASSIVE {loc} library min", min(lib), r["library_min"]),
                 (f"MASSIVE {loc} library max", max(lib), r["library_max"])]
    rows += [(f"Figure 2D {k}", E["fig2_panel_d"][k], v) for k, v in P["fig2_panel_d"].items()]
    for m, r in P["table7_budget"].items():
        for k, (lo, hi) in r.items():
            rows += [(f"Table 7 {m} {k} min", E["budget"][m][k][0], lo), (f"Table 7 {m} {k} max", E["budget"][m][k][1], hi)]
    for s, v in P["table5_jev_mean_gain_over_names"].items():
        rows.append((f"Table 5 Jev mean gain over names {s}", E["transfer_jev_mean_gain_over_names"][s], v))
    bad = [r for r in rows if not close(r[1], r[2])]
    print(f"printed paper values: {len(rows)} checked, {len(rows) - len(bad)} reproduced, {len(bad)} differ")
    for what, x, v in bad:
        print(f"    {what}: derived {x} vs printed {v}")
    return bool(bad)


def main():
    bad = 0
    for f in FILES:
        got, ref = K.DERIVED / f, K.HERE / "reference" / f
        if not got.exists():
            print(f"{f}: not produced (run the scripts first)")
            bad += 1
            continue
        a, b = K.jread(got), K.jread(ref)
        diff = walk(a, b, "", [])
        print(f"{f}: {count(b)} numbers, {'identical' if not diff else f'{len(diff)} differences'}")
        for d in diff[:20]:
            print("   ", d)
        bad += bool(diff)
    if (K.DERIVED / "extra_stats.json").exists():
        bad += printed_checks()
    else:
        print("extra_stats.json: not produced (run paper/extra_stats.py)")
        bad += 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
