"""Accuracy evaluator for the decision model: 1 if the chosen option is the gold option, else 0.

Its details carry what the scorer's train command reports for a misrouted request (request text, gold, chosen, p(gold), and
any rule or parse note), so ReAPO's get_full_results lists every failure with the same fields.
"""
from uipath.eval.evaluators import BaseEvaluator
from uipath.eval.evaluators.base_evaluator import (
    BaseEvaluationCriteria,
    BaseEvaluatorConfig,
    BaseEvaluatorJustification,
)
from uipath.eval.models import EvaluationResult, NumericEvaluationResult, WorkloadExecution


class DecisionCriteria(BaseEvaluationCriteria):
    expected_output: dict  # {"intent": "<gold option name>"}


class DecisionConfig(BaseEvaluatorConfig[DecisionCriteria]):
    name: str = "DecisionAccuracyEvaluator"


class DecisionJustification(BaseEvaluatorJustification):
    request: str = ""
    p_gold: float | None = None
    note: str = ""


class DecisionAccuracyEvaluator(BaseEvaluator[DecisionCriteria, DecisionConfig, DecisionJustification]):
    @classmethod
    def get_evaluator_id(cls) -> str:
        return "DecisionAccuracyEvaluator"

    async def evaluate(self, workload_execution: WorkloadExecution,
                       evaluation_criteria: DecisionCriteria) -> EvaluationResult:
        gold = str((evaluation_criteria.expected_output or {}).get("intent", ""))
        out = workload_execution.workload_output
        inp = workload_execution.agent_input
        request = str(inp.get("request", "")) if isinstance(inp, dict) else ""
        if not isinstance(out, dict) or out.get("type") == "error":
            return NumericEvaluationResult(score=0.0, details=DecisionJustification(
                expected=gold, actual="run error", request=request,
                note=str(out.get("details", ""))[:300] if isinstance(out, dict) else str(out)[:300]))
        chosen = str(out.get("intent", ""))
        p = out.get("p_gold")
        return NumericEvaluationResult(
            score=float(chosen == gold),
            details=DecisionJustification(
                expected=gold, actual=chosen, request=request,
                p_gold=round(float(p), 3) if isinstance(p, (int, float)) else None,
                note=str(out.get("note") or "")),
        )
