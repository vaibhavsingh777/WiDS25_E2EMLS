import numpy as np
import torch

from plantdx.metrics import classification_report, expected_calibration_error, fit_temperature


def test_macro_f1_exposes_minority_failure():
    y = np.array([0] * 95 + [1] * 5)
    pred = np.zeros(100, dtype=int)  # always predict majority
    rep = classification_report(y, pred, num_classes=2)
    assert rep["accuracy"] == 0.95
    assert rep["worst_class_recall"] == 0.0 and rep["worst_class"] == 1
    assert rep["macro_f1"] < 0.5


def test_ece_zero_when_calibrated_and_positive_when_overconfident():
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(perfect, y) == 0.0
    over = np.array([[0.99, 0.01]] * 4)  # 50% accurate at 99% confidence
    assert expected_calibration_error(over, y) > 0.4


def test_temperature_scaling_softens_overconfident_logits():
    g = torch.Generator().manual_seed(0)
    labels = torch.randint(0, 5, (2000,), generator=g)
    logits = torch.randn(2000, 5, generator=g)
    logits[torch.arange(2000), labels] += 1.0  # weakly informative...
    t = fit_temperature(logits * 10, labels)  # ...but scaled to be overconfident
    assert t > 3
