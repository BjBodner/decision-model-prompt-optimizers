"""Scorer of the {{TENANT}} tenant, as FAPO's Scorer interface would express it (reference only).

The real scoring runs in the study's scorer outside this workspace; code/run_eval.py writes its per-request results
in this shape. composite_score is exact match of the chosen option against expected.label, so the mean composite
score is accuracy in %. score_breakdown.p_gold is the decision model's probability for the gold option.
"""


class Scorer:
    def validate_case(self, case, scoring_profile=None):
        assert "label" in case["expected"], "missing expected.label"

    def score_case(self, case, output_text, scoring_profile=None, p_gold=None):
        em = 100.0 if output_text.strip() == case["expected"]["label"] else 0.0
        return {"composite_score": em, "score_breakdown": {"exact_match": em, "p_gold": p_gold}}
