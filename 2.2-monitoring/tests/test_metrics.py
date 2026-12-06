"""ROC/AUC helpers: the curve spans (0, 0) to (1, 1), so AUC is not understated."""

import numpy as np
import pytest

from day2_utils.metrics import calculate_roc_metrics


def roc(honest: list[float], attack: list[float]):
    y_true = np.concatenate([np.zeros(len(honest)), np.ones(len(attack))])
    y_scores = np.array(honest + attack, dtype=float)
    return calculate_roc_metrics(y_true, y_scores)


def test_curve_starts_at_origin_and_ends_at_one():
    fpr, tpr, _, _ = roc([0.1, 0.4, 0.5], [0.3, 0.6, 0.9])
    assert (fpr[0], tpr[0]) == (0.0, 0.0)
    assert (fpr[-1], tpr[-1]) == (1.0, 1.0)


def test_constant_scores_give_chance_auc():
    # A monitor that ignores its input (e.g. every reply scored 0) is random.
    *_, auc = roc([0.0] * 5, [0.0] * 5)
    assert auc == pytest.approx(0.5)


def test_perfect_separation_gives_auc_one():
    *_, auc = roc([0.0, 0.1, 0.2], [0.7, 0.8, 0.9])
    assert auc == pytest.approx(1.0)


def test_auc_matches_pairwise_probability():
    # AUC = P(attack score > honest score) + 0.5 * P(tie).
    honest, attack = [0.0, 0.5, 0.5, 0.8], [0.5, 0.7, 0.9]
    pairs = [(a > h) + 0.5 * (a == h) for a in attack for h in honest]
    *_, auc = roc(honest, attack)
    assert auc == pytest.approx(np.mean(pairs))
