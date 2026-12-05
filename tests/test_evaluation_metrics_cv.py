from src.evaluation_metrics import summarize, choose_threshold, evaluate_lfw_folds
import pytest


def test_summarize_failed_pairs():
    rows = [
        {"label": 1, "status": "ok", "predicted": 1},
        {"label": 0, "status": "ok", "predicted": 0},
        {"label": 1, "status": "error", "predicted": None},
        {"label": 0, "status": "ok", "predicted": 1},
    ]
    m = summarize(rows, 0.7)
    assert (m["pairs_total"], m["pairs_scored"], m["pairs_failed"]) == (4, 3, 1)
    assert m["accuracy_scored"] == pytest.approx(2/3)
    assert m["end_to_end_success_rate"] == .5
    assert m["far_fpr"] == .5


def test_threshold_uses_scores_not_test_fold():
    rows = [{"label": 1, "status": "ok", "similarity": .8},
            {"label": 0, "status": "ok", "similarity": .2}]
    threshold = choose_threshold(rows)
    assert .2 < threshold < .8


def test_cv_never_calibrates_on_heldout_fold():
    rows = [
        {"pair_id": 0, "label": 1, "similarity": .99, "status": "ok"},
        {"pair_id": 1, "label": 0, "similarity": .98, "status": "ok"},
        {"pair_id": 2, "label": 1, "similarity": .7, "status": "ok"},
        {"pair_id": 3, "label": 0, "similarity": .1, "status": "ok"},
    ]
    cv_rows, folds, overall = evaluate_lfw_folds(rows, n_folds=2, fold_size=2)
    assert len(folds) == 2
    assert cv_rows[0]["cv_threshold"] == pytest.approx(.4)
    assert cv_rows[2]["cv_threshold"] == pytest.approx(.985)
    assert overall["pairs_total"] == 4


def test_cv_requires_order():
    with pytest.raises(ValueError):
        evaluate_lfw_folds([{"pair_id": 2}] * 4, n_folds=2, fold_size=2)
