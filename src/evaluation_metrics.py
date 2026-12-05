"""Pure evaluation logic for LFW face verification.

No TensorFlow/DeepFace dependency. Positive class: Same (1).
"""
from __future__ import annotations
from collections import Counter
from math import isfinite


def safe_div(a: float, b: float):
    return float(a / b) if b else None


def summarize(rows, threshold: float, *, model: str = "ArcFace") -> dict:
    """Metrics on successfully processed pairs AND processing failures separately."""
    valid = [r for r in rows if r["status"] == "ok" and r.get("predicted") is not None]
    tp = sum(int(r["label"] == 1 and r["predicted"] == 1) for r in valid)
    tn = sum(int(r["label"] == 0 and r["predicted"] == 0) for r in valid)
    fp = sum(int(r["label"] == 0 and r["predicted"] == 1) for r in valid)
    fn = sum(int(r["label"] == 1 and r["predicted"] == 0) for r in valid)
    return {
        "model": model, "threshold": float(threshold),
        "pairs_total": len(rows), "pairs_scored": len(valid),
        "pairs_failed": len(rows) - len(valid),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy_scored": safe_div(tp + tn, len(valid)),
        "end_to_end_success_rate": safe_div(tp + tn, len(rows)),
        "precision": safe_div(tp, tp + fp),
        "recall_tpr": safe_div(tp, tp + fn),
        "f1": safe_div(2 * tp, 2 * tp + fp + fn),
        "far_fpr": safe_div(fp, fp + tn),
        "frr_fnr": safe_div(fn, fn + tp),
    }


def choose_threshold(train_rows: list[dict]) -> float:
    """Pick threshold maximizing balanced accuracy using TRAIN folds only.

    Ties choose the largest threshold, discouraging false accepts.
    """
    valid = [r for r in train_rows if r["status"] == "ok"
             and r.get("similarity") is not None and isfinite(float(r["similarity"]))]
    positive = [r for r in valid if int(r["label"]) == 1]
    negative = [r for r in valid if int(r["label"]) == 0]
    if not positive or not negative:
        raise ValueError("Threshold calibration requires both Same and Different in training folds")
    # O(n log n): scan sorted unique scores instead of recomputing all scores
    # for every threshold candidate (important for 6,000 LFW pairs).
    counts = Counter((float(r["similarity"]), int(r["label"])) for r in valid)
    unique_scores = sorted({score for score, _ in counts})
    pos_total, neg_total = len(positive), len(negative)
    true_positive, true_negative = pos_total, 0  # threshold <= minimum
    best_score = -1.0
    best_threshold = -1.0

    def consider(t):
        nonlocal best_score, best_threshold
        balanced = (true_positive / pos_total + true_negative / neg_total) / 2
        if balanced > best_score + 1e-12 or (abs(balanced - best_score) <= 1e-12 and t > best_threshold):
            best_score, best_threshold = balanced, t

    consider(-1.0)
    for i, score in enumerate(unique_scores):
        true_positive -= counts[(score, 1)]
        true_negative += counts[(score, 0)]
        if i + 1 < len(unique_scores):
            candidate = (score + unique_scores[i + 1]) / 2
        elif score < 1.0:
            candidate = (score + 1.0) / 2
        else:
            continue  # Cannot set threshold >1.0
        consider(candidate)
    return float(best_threshold)


def evaluate_lfw_folds(rows: list[dict], *, n_folds: int = 10, fold_size: int = 600) -> tuple[list[dict], list[dict], dict]:
    """Cross-validated threshold: each fold tested only with a threshold from other folds.

    Requires full official 6000 pair order, with 600 pairs/fold.
    """
    if len(rows) != n_folds * fold_size:
        raise ValueError("10-fold LFW evaluation requires complete 6000 pairs in original order")
    if [int(r["pair_id"]) for r in rows] != list(range(len(rows))):
        raise ValueError("Pairs must preserve original sequential order and pair_id")
    predicted_rows = [dict(r) for r in rows]
    folds = []
    for fold in range(n_folds):
        start, stop = fold * fold_size, (fold + 1) * fold_size
        train = predicted_rows[:start] + predicted_rows[stop:]
        threshold = choose_threshold(train)
        heldout = predicted_rows[start:stop]
        for r in heldout:
            r["fold"] = fold + 1
            r["cv_threshold"] = threshold
            if r["status"] == "ok" and r.get("similarity") is not None:
                r["predicted_cv"] = int(float(r["similarity"]) >= threshold)
                r["correct_cv"] = int(r["predicted_cv"] == int(r["label"]))
            else:
                r["predicted_cv"] = None
                r["correct_cv"] = None
        fold_metrics = summarize(
            [{**r, "predicted": r.get("predicted_cv")} for r in heldout], threshold
        )
        fold_metrics["fold"] = fold + 1
        folds.append(fold_metrics)
    overall = summarize(
        [{**r, "predicted": r.get("predicted_cv")} for r in predicted_rows],
        float(sum(f["threshold"] for f in folds) / n_folds),
    )
    overall["protocol"] = "LFW 10-fold: calibration on 9 folds, evaluation on held-out fold"
    overall["cv_threshold_min"] = min(f["threshold"] for f in folds)
    overall["cv_threshold_max"] = max(f["threshold"] for f in folds)
    overall["cv_threshold_mean"] = overall["threshold"]
    return predicted_rows, folds, overall
