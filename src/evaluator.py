from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix



def evaluate_model(model, X_test, y_test):
    """Обчислює основні метрики якості класифікації."""
    y_pred = model.predict(X_test)

    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="macro"),
        "Recall": recall_score(y_test, y_pred, average="macro"),
        "F1-score": f1_score(y_test, y_pred, average="macro")
    }

def plot_confusion_matrix(model, X_test, y_test, title):
    """Будує матрицю плутанини для моделі класифікації."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

    plt.title(title)
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.tight_layout()
    plt.show()

def plot_model_comparison(results_df):
    """Будує графік порівняння метрик моделей."""
    df = results_df.copy()
    df["Configuration"] = df["Model"] + "\n" + df["Parameter"]

    df.set_index("Configuration")[
        ["Accuracy", "Precision", "Recall", "F1-score"]
    ].plot(kind="bar", figsize=(12, 6))

    plt.title("Classification models comparison")
    plt.ylabel("Score")
    plt.xlabel("Model configuration")
    plt.ylim(0.9, 1.0)
    plt.xticks(rotation=0)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()