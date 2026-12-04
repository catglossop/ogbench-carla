from __future__ import annotations


def choose(
    scores: list[dict[str, float]],
    threshold: float,
    *,
    goal_weight: float = 1.0,
    progress_weight: float = 1.0,
    correctness_weight: float = 0.0,
    risk_weight: float = 1.0,
    crash_weight: float = 1.0,
    offroad_weight: float = 1.0,
    traffic_weight: float = 1.0,
    crash_threshold: float | None = None,
    offroad_threshold: float | None = None,
    traffic_threshold: float | None = None,
) -> tuple[int, list[bool], list[float]]:
    """Reject unsafe candidates, then maximize goal/progress utility."""
    if correctness_weight and any('correctness' not in value for value in scores):
        raise ValueError('Nonzero correctness weight requires scored correctness for every candidate')
    risks = [
        crash_weight * value["crash"]
        + offroad_weight * value["offroad"]
        + traffic_weight * value["traffic_violation"]
        for value in scores
    ]
    utility = [
        goal_weight * value["goal"] + progress_weight * value["progress"] + correctness_weight * value.get("correctness", 0.0) - risk_weight * risk
        for value, risk in zip(scores, risks)
    ]
    crash_threshold = threshold if crash_threshold is None else crash_threshold
    offroad_threshold = threshold if offroad_threshold is None else offroad_threshold
    traffic_threshold = threshold if traffic_threshold is None else traffic_threshold
    accepted = [
        value["crash"] < crash_threshold
        and value["offroad"] < offroad_threshold
        and value["traffic_violation"] < traffic_threshold
        for value in scores
    ]
    candidates = [index for index, is_accepted in enumerate(accepted) if is_accepted]
    if candidates:
        best = max(candidates, key=lambda index: utility[index])
    else:
        # No candidate passes the gates: choose minimum weighted risk, then utility.
        best = min(range(len(scores)), key=lambda index: (risks[index], -utility[index]))
    return best, accepted, utility
