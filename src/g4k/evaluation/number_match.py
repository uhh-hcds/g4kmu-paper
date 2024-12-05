"""Replacement of ExactMatch. To be moved into `encourage`."""

import math

from encourage.llm.response_wrapper import ResponseWrapper
from encourage.metrics.metric import Metric, MetricOutput

EPSILON = 1e-10


def compute_score(pd: str, gt: str) -> bool:
    """Given two strings pd and gt, find out whether pd is a correct answer to gt.

    Assume that gt is in correct format, i.e. either 'yes' 'no' or represents a float.
    """
    if gt in ["yes", "no"]:
        return gt == pd
    pd = pd.replace(" ", "")
    # when pd contains %, there are two possible interpretations
    pd_list = [pd.replace("%", "e-2"), pd.replace("%", "")] if "%" in pd else [pd]
    try:
        pd_num = [float(x) for x in pd_list]
    except ValueError:
        return False
    if "%" not in pd:
        # there could be a "million"
        x = pd_num[0]
        pd_num += [x * 1e6, x * 1e-6]
    # there could be a minus sign
    pd_num += [-x for x in pd_num]
    gt_num = float(gt)
    gt_abs = abs(gt_num)
    if gt_abs < EPSILON:
        return abs(pd_num[0]) < EPSILON
    ratio = [x / gt_num for x in pd_num]
    if all(r < 0.6 or r > 2.1 for r in ratio):
        return False
    if any(0.999 <= r <= 1.001 for r in ratio):
        # this is good enough - financial people never care about more than 3 digits
        return True
    scale = 0.1 ** math.floor(math.log10(gt_abs))
    # scale ground truth to something near 1, and try several possible roundings
    gt_num *= scale
    if gt_num >= 6:
        gt_num *= 0.1
        scale *= 0.1
    pd_num = [x * scale for x in pd_num]
    for i in range(4):
        g_round = round(gt_num, i)
        if any(abs(g_round - x) < EPSILON for x in pd_num):
            return True
    return False


def compute_exact_score(pd: str, gt: str) -> bool:
    """Given two strings pd and gt, find out whether pd is a correct answer to gt.

    Assume that gt is in correct format, i.e. either 'yes' 'no' or represents a float.
    Assume that pd is either 'yes' 'no' or represents a float, or 'None'.
    """
    if gt in ["yes", "no"]:
        return gt == pd
    if pd in ["yes", "no", "None"]:
        return False
    gt_num = float(gt)
    pd_num = float(pd)
    gt_abs = abs(gt_num)
    pd_abs = abs(pd_num)
    if gt_abs < EPSILON:
        return pd_abs < EPSILON
    if pd_abs < EPSILON:
        return False
    quotient = pd_abs / gt_abs
    quotient *= 0.1 ** math.floor(math.log10(quotient))
    # quotient should be around 1 or 10
    if quotient > 5:
        quotient *= 0.1
    return abs(quotient - 1) < EPSILON


class NumberMatch(Metric):
    """Computes the exact match for the generated answers."""

    def __init__(self) -> None:
        super().__init__(
            name="number_match",
            description="Match numbers or booleans for the generated answers",
            required_meta_data=["reference_answer"],
        )

    def __call__(self, responses: ResponseWrapper) -> MetricOutput:
        """Calls the metric calculation."""
        self.validate_nested_keys(responses)

        scores = []
        for r in responses:
            pd = r.response
            gt = r.meta_data["reference_answer"]
            scores.append(int(compute_exact_score(pd, gt)))

        score = 100.0 * sum(scores) / len(scores) if scores else 0.0
        return MetricOutput(score=score, raw=scores)
