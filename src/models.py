from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def train_random_forest(X, y, n_estimators=100):
    """Навчає та повертає модель Random Forest."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42
    )
    model.fit(X, y)
    return model


def train_logistic_regression(X, y, C=1.0):
    """Навчає та повертає модель Logistic Regression."""
    model = LogisticRegression(
        C=C,
        max_iter=2000,
        random_state=42
    )
    model.fit(X, y)
    return model