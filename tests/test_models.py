import pytest

from src.data_loader import load_dataset
from src.preprocessor import preprocess_data
from src.models import train_random_forest, train_logistic_regression


@pytest.fixture(scope="module")
def prepared_data():
    X, y = load_dataset()
    return preprocess_data(X, y)


def test_data_shape():
    X, y = load_dataset()

    assert X.shape == (1797, 64)
    assert y.shape == (1797,)


def test_preprocessing(prepared_data):
    X_train, X_test, y_train, y_test, scaler = prepared_data

    assert X_train.shape == (1437, 64)
    assert X_test.shape == (360, 64)
    assert len(y_train) == 1437
    assert len(y_test) == 360


def test_random_forest(prepared_data):
    X_train, X_test, y_train, y_test, _ = prepared_data

    model = train_random_forest(X_train, y_train)

    assert len(model.predict(X_test)) == len(y_test)
    assert model.score(X_test, y_test) > 0.5


def test_logistic_regression(prepared_data):
    X_train, X_test, y_train, y_test, _ = prepared_data

    model = train_logistic_regression(X_train, y_train)

    assert len(model.predict(X_test)) == len(y_test)
    assert model.score(X_test, y_test) > 0.5