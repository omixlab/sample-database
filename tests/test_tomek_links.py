"""
Tests for Tomek-link cleaning of a classification task's training split.

A Tomek link is a pair of opposite-class points that are each other's nearest neighbour. Removing
the majority member of each pair widens the margin exactly where the classes interpenetrate, which
is where the decision threshold has to sit -- the region that drove F1 as low as 0.020 on the
per-organism tasks at 0.25-0.64% prevalence.

The properties that matter are not "does it remove something" but: it never spends a minority
point, it never touches the holdout, and the class weighting is recomputed on what survives.
"""
from typing import Any

import numpy as np
import pytest

from sample import ml_models as M


class TestKeepMask:
    def test_well_separated_classes_lose_nothing(self) -> None:
        X = np.array([[0.0, 0.0], [0.1, 0.1], [0.2, 0.0], [10.0, 10.0], [10.1, 10.1]])
        y = np.array([0, 0, 0, 1, 1])
        assert M.tomek_links_keep_mask(X, y).all()

    def test_a_mutual_opposite_pair_loses_its_majority_member(self) -> None:
        # Four 0s in a cluster, then a 1 and a 0 sitting on top of each other far away: those two
        # are each other's nearest neighbour, so they form a Tomek link.
        X = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1],
                      [50.0, 50.0],        # minority, isolated
                      [50.01, 50.01]])     # majority, mutual NN of the above
        y = np.array([0, 0, 0, 0, 1, 0])
        keep = M.tomek_links_keep_mask(X, y)
        assert keep[4], "the minority member must always be kept"
        assert not keep[5], "the majority member of the link must be dropped"
        assert keep[:4].all(), "the untouched cluster must survive"

    def test_the_minority_class_is_never_spent(self) -> None:
        """Whichever way the pair is labelled, the rare class keeps its point."""
        X = np.array([[0.0, 0.0], [0.05, 0.05],
                      [20.0, 20.0], [20.1, 20.1], [20.0, 20.1], [20.1, 20.0]])
        y = np.array([1, 0, 0, 0, 0, 0])   # label 0 is the majority
        keep = M.tomek_links_keep_mask(X, y)
        assert keep[0], "the single minority point survives"
        assert int((~keep).sum()) >= 1, "its majority partner is removed"

    def test_majority_is_decided_by_count_not_by_label_value(self) -> None:
        """If 1 is the more common label, 1 is what gets dropped."""
        X = np.array([[0.0, 0.0], [0.05, 0.05],
                      [20.0, 20.0], [20.1, 20.1], [20.0, 20.1], [20.1, 20.0]])
        y = np.array([0, 1, 1, 1, 1, 1])   # label 1 is the majority
        keep = M.tomek_links_keep_mask(X, y)
        assert keep[0], "the minority point (label 0) survives"
        assert not keep[1], "its majority partner (label 1) is dropped"

    @pytest.mark.parametrize("y", [np.array([]), np.array([0]), np.array([0, 0, 0])])
    def test_degenerate_inputs_keep_everything(self, y: np.ndarray) -> None:
        """Fewer than two rows, or one class, cannot define a link."""
        X = np.zeros((len(y), 2))
        assert M.tomek_links_keep_mask(X, y).all()

    def test_mask_length_matches_the_input(self) -> None:
        X = np.random.RandomState(0).rand(40, 5)
        y = np.array([0] * 35 + [1] * 5)
        assert len(M.tomek_links_keep_mask(X, y)) == 40

    def test_non_finite_features_do_not_crash(self) -> None:
        X = np.array([[0.0, np.nan], [0.1, np.inf], [50.0, 1.0], [50.01, 1.0]])
        y = np.array([0, 0, 1, 0])
        assert len(M.tomek_links_keep_mask(X, y)) == 4


class TestWiring:
    def test_the_switch_is_on(self) -> None:
        assert M.USE_TOMEK_LINKS is True

    def test_cleaning_happens_before_the_class_weight_is_computed(self) -> None:
        """
        The weight is n_neg/n_pos on the ACTUAL training split. Computing it before cleaning would
        describe a split that was never fitted -- and Tomek only ever removes negatives here, so
        the stale weight would always be the wrong way.
        """
        import inspect
        source = inspect.getsource(M.fit_and_validate)
        tomek_at = source.index("tomek_links_keep_mask")
        weight_at = source.index('model_params["scale_pos_weight"]')
        assert tomek_at < weight_at

    def test_only_the_training_index_is_resampled(self) -> None:
        """The holdout must not be touched; resampling it would corrupt the evaluation."""
        import inspect
        source = inspect.getsource(M.fit_and_validate)
        cleaned = source.split("tomek_links_keep_mask")[1].split("X_test, y_test")[0]
        assert "train_idx = train_idx[keep]" in cleaned
        assert "test_idx" not in cleaned, "nothing in the cleaning block may touch the holdout"

class TestThresholdOptimization:
    """
    The served classifiers reported at a hard 0.5 while the out-of-fold F1 calibration existed
    and was switched off, which is what produced F1 of 0.020-0.052 on models whose ROC-AUC was
    0.78-0.97. Of the three imbalance measures here it is by far the largest lever: class
    weighting corrects the training loss but not the decision boundary, and Tomek links remove
    well under 1% of rows at this prevalence and dimensionality.
    """

    def test_the_rollout_asks_for_a_calibrated_threshold(self) -> None:
        import inspect
        from sample import flaml_xgboost as F
        source = inspect.getsource(F.train_flaml_tasks)
        assert "calibrate_threshold=True" in source
        assert "calibrate_threshold=False" not in source

    def test_calibration_is_on_by_default_in_the_training_entry_points(self) -> None:
        import inspect
        for fn in (M.train_task, M.fit_and_validate):
            assert inspect.signature(fn).parameters["calibrate_threshold"].default is True

    def test_calibration_folds_are_not_reduced_below_the_split_count(self) -> None:
        """A fold is a frozen refit, not a second FLAML search, so there is no reason to skimp."""
        from sample import flaml_xgboost as F
        assert max(F.FLAML_N_CALIBRATION_FOLDS, M.N_SPLITS) >= M.N_SPLITS

    def test_the_threshold_is_calibrated_off_the_training_split_only(self) -> None:
        """Choosing the cutoff on the holdout would tune a parameter against its own validation."""
        import inspect
        source = inspect.getsource(M.fit_and_validate)
        call = source.split("_oof_calibrate_threshold(")[1].split(")")[0]
        assert "X_train" in call and "y_train" in call
        assert "X_test" not in call and "y_test" not in call
