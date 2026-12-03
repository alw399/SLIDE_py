"""Regression checks for binary ROC AUC and split-specific preprocessing."""

import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Load the real scoring and knockoff modules without initializing optional R exports.
_PACKAGE = '_loveslide_scoring_tests'
package = types.ModuleType(_PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[1] / 'src' / 'loveslide')]
sys.modules[_PACKAGE] = package
Estimator = importlib.import_module(f'{_PACKAGE}.score').Estimator


class ROCAUCTests(unittest.TestCase):
    def test_continuous_rankings_survive_thresholds_and_out_of_range_scores(self):
        estimator = Estimator()
        y = np.array([0, 0, 1, 1])
        for scores in ([0.1, 0.2, 0.3, 0.4], [0.6, 0.7, 0.8, 0.9],
                       [-3, -2, -1, 0], [1, 2, 3, 4]):
            with self.subTest(scores=scores):
                self.assertEqual(estimator.score(scores, y), 1.0)

    def test_tied_and_reversed_rankings(self):
        estimator = Estimator()
        y = np.array([0, 0, 1, 1])
        self.assertEqual(estimator.score([0.2, 0.2, 0.2, 0.2], y), 0.5)
        self.assertEqual(estimator.score([0.4, 0.3, 0.2, 0.1], y), 0.0)

    def test_single_class_still_returns_none(self):
        self.assertIsNone(Estimator().score([0.1, 0.2], [0, 0]))

    def test_logistic_evaluation_uses_probabilities_and_predict_keeps_labels(self):
        X_train = np.array([-4, -3, -2, -1, 1, 2, 3, 4]).reshape(-1, 1)
        y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        X_test = np.array([-0.4, -0.3, -0.2, -0.1]).reshape(-1, 1)
        y_test = np.array([0, 0, 1, 1])
        estimator = Estimator(model='logistic', scaler=None)
        split = (X_train, X_test, y_train, y_test)
        with patch.object(estimator, 'train_test_split', return_value=split):
            scores = estimator.evaluate(X_train, y_train, n_iters=1)
        assert_allclose(scores, [1.0])
        assert_allclose(estimator.predict(X_test), np.zeros(4))
        probabilities = estimator.model.predict_proba(X_test)[:, 1]
        assert_allclose(estimator.predict_scores(X_test), probabilities)
        self.assertTrue(np.all(probabilities < 0.5))

    def test_scalers_fit_only_training_data_and_reset_each_split(self):
        y_train = np.array([0, 0, 1, 1])
        y_test = np.array([0, 1])
        splits = [
            (np.array([[0.0], [1.0], [2.0], [3.0]]),
             np.array([[100.0], [200.0]]), y_train, y_test),
            (np.array([[10.0], [12.0], [14.0], [16.0]]),
             np.array([[18.0], [20.0]]), y_train, y_test),
        ]
        for name, factory in [('standard', StandardScaler),
                              ('minmax', lambda: MinMaxScaler(feature_range=(-1, 1)))]:
            with self.subTest(scaler=name):
                estimator = Estimator(scaler=name)
                with patch.object(estimator, 'train_test_split', side_effect=splits), \
                        patch.object(estimator, 'fit', wraps=estimator.fit) as fit, \
                        patch.object(estimator, 'predict_scores', wraps=estimator.predict_scores) as predict:
                    estimator.evaluate(splits[0][0], y_train, n_iters=2)
                for i, (X_train, X_test, _, _) in enumerate(splits):
                    expected = factory().fit(X_train)
                    assert_allclose(fit.call_args_list[i].args[0], expected.transform(X_train))
                    assert_allclose(predict.call_args_list[i].args[0], expected.transform(X_test))

    def test_evaluation_matches_independent_sklearn_pipeline(self):
        rng = np.random.default_rng(17)
        X = rng.normal(size=(100, 4))
        X[:, 1] *= 100
        y = (X[:, 0] + 0.01 * X[:, 1] + rng.normal(scale=0.3, size=100) > 0).astype(int)
        for model_name, model_type in [('linear', LinearRegression),
                                       ('logistic', LogisticRegression)]:
            for scaler_name in ['standard', 'minmax', None]:
                with self.subTest(model=model_name, scaler=scaler_name):
                    estimator = Estimator(model=model_name, scaler=scaler_name)
                    actual = estimator.evaluate(pd.DataFrame(X), pd.DataFrame(y), n_iters=3, test_size=0.25)
                    expected = []
                    for seed in range(3):
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=0.25, random_state=seed)
                        steps = []
                        if scaler_name == 'standard':
                            steps.append(StandardScaler())
                        elif scaler_name == 'minmax':
                            steps.append(MinMaxScaler(feature_range=(-1, 1)))
                        steps.append(model_type())
                        model = make_pipeline(*steps).fit(X_train, y_train)
                        predictions = (model.predict_proba(X_test)[:, 1] if model_name == 'logistic'
                                       else model.predict(X_test))
                        expected.append(roc_auc_score(y_test, predictions))
                    assert_allclose(actual, expected)

    def test_single_feature_series_and_inputs_are_preserved(self):
        X = pd.Series(np.linspace(-2, 2, 40))
        y = pd.DataFrame({'label': (X > 0).astype(int)})
        original_X, original_y = X.copy(), y.copy()
        scores = Estimator().evaluate(X, y, n_iters=3)
        assert_allclose(scores, np.ones(3))
        pd.testing.assert_series_equal(X, original_X)
        pd.testing.assert_frame_equal(y, original_y)

    def test_public_scale_features_keeps_existing_behavior(self):
        X = pd.Series([1.0, 2.0, 4.0])
        assert_allclose(Estimator.scale_features(X, 'standard'),
                        StandardScaler().fit_transform(X.to_numpy().reshape(-1, 1)))
        assert_allclose(Estimator.scale_features(X, 'minmax', feature_range=(0, 1)),
                        MinMaxScaler().fit_transform(X.to_numpy().reshape(-1, 1)))
        assert_allclose(Estimator.scale_features(X, None), X.to_numpy().reshape(-1, 1))


if __name__ == '__main__':
    unittest.main()
