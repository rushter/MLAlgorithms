# coding=utf-8
import logging

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score

try:
    from sklearn.model_selection import train_test_split
except ImportError:
    from sklearn.cross_validation import train_test_split

from mla.ensemble import RandomForestClassifier
from mla.pca import PCA


@pytest.mark.parametrize("solver", ["svd", "eigen"])
@pytest.mark.parametrize("n_components", [1, 2])
def test_pca_orders_components_by_explained_variance(solver, n_components, caplog):
    # The second axis accounts for four fifths of the total variance.
    X = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    pca = PCA(n_components, solver=solver)
    with caplog.at_level(logging.INFO):
        pca.fit(X)

    ratios = np.fromstring(caplog.messages[-1].split("[")[1].strip("]"), sep=" ")
    np.testing.assert_allclose(ratios, [0.8, 0.2][:n_components])
    # The sign of a principal axis is arbitrary.
    expected = X[:, ::-1][:, :n_components]
    np.testing.assert_allclose(np.abs(pca.transform(X)), np.abs(expected), atol=1e-12)


@pytest.fixture
def dataset():
    # Generate a random binary classification problem.
    return make_classification(
        n_samples=1000,
        n_features=100,
        n_informative=75,
        random_state=1111,
        n_classes=2,
        class_sep=2.5,
    )


# TODO: fix
@pytest.mark.skip()
def test_PCA(dataset):
    X, y = dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=1111
    )
    p = PCA(50, solver="eigen")

    # fit PCA with training set, not the entire dataset
    p.fit(X_train)
    X_train_reduced = p.transform(X_train)
    X_test_reduced = p.transform(X_test)

    model = RandomForestClassifier(n_estimators=25, max_depth=5)
    model.fit(X_train_reduced, y_train)
    predictions = model.predict(X_test_reduced)[:, 1]
    score = roc_auc_score(y_test, predictions)
    assert score >= 0.75
