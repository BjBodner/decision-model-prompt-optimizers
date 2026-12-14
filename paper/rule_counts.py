"""How often the text rules stopped the step-wise optimizers. Writes derived/rule_counts.json.

Reads data/<ds>/runs/<gepa|textgrad|trace>/rule_events.jsonl: the rule-related events of each run's log, reduced to
their type and the class of the reason (no text):
  GEPA      eval_rejected events (a whole candidate scored 0) per 30-proposal run, with the reason
  TextGrad  reverted_field events (one field reverted to its old text) and kept steps
  Trace     same as TextGrad

  python paper/rule_counts.py
"""
import json
from collections import Counter

import common as K


def main():
    out = {}
    for m in ["gepa", "textgrad", "trace"]:
        c = Counter()
        for ds in K.DSS:
            for line in (K.DATA / ds / "runs" / m / "rule_events.jsonl").open(encoding="utf-8"):
                r = json.loads(line)
                t, w = r["type"], r.get("why", "")
                if t in ("eval_rejected", "reverted_field"):
                    c[t] += 1
                    c[t + "_" + (w if w in ("instr150", "desc30", "copy") else "other")] += 1
                if t == "step":
                    c["steps"] += 1
                    c["kept"] += bool(r.get("kept"))
                    c["no_valid_change"] += w == "no_valid_change"
        out[m] = dict(c)
    out["gepa"]["proposals"] = 30 * len(K.DSS)
    out["gepa"]["rejected_share_pct"] = round(100 * out["gepa"].get("eval_rejected", 0) / out["gepa"]["proposals"], 1)
    K.DERIVED.mkdir(parents=True, exist_ok=True)
    (K.DERIVED / "rule_counts.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
