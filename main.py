import pandas as pd
from src.data_loader import load_dataset
from src.preprocessor import preprocess_data
from src.models import train_random_forest, train_logistic_regression
from src.evaluator import evaluate_model
from src.evaluator import plot_confusion_matrix
from src.evaluator import plot_model_comparison
from src.clustering import analyze_clusters
from src.clustering import plot_clustering_results
from src.clustering import plot_clusters
import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline



if __name__ == "__main__":
    X, y = load_dataset()

    print("Dataset shape:", X.shape)
    print("Target shape:", y.shape)
    print("Classes:", sorted(set(y.tolist())))
    print("Missing values:", (X != X).sum())

    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    results = []

    # Дослідження Random Forest
    for n in [10, 50, 100]:
        model = train_random_forest(X_train, y_train, n_estimators=n)

        results.append({
            "Model": "Random Forest",
            "Parameter": f"n_estimators={n}",
            **evaluate_model(model, X_test, y_test)
        })

    # Дослідження Logistic Regression
    for c in [0.01, 0.1, 1]:
        model = train_logistic_regression(X_train, y_train, C=c)

        results.append({
            "Model": "Logistic Regression",
            "Parameter": f"C={c}",
            **evaluate_model(model, X_test, y_test)
        })

    # Формування таблиці результатів
    results_df = pd.DataFrame(results)

    print("\nClassification results:")
    print(results_df.to_string(index=False, float_format="%.4f"))

    rf_model = train_random_forest(X_train, y_train, n_estimators=100)
    lr_model = train_logistic_regression(X_train, y_train, C=1)

    plot_confusion_matrix(
        rf_model, X_test, y_test, "Random Forest"
    )

    plot_confusion_matrix(
        lr_model, X_test, y_test, "Logistic Regression"
    )

    plot_model_comparison(results_df)


    clustering_results = analyze_clusters(X_train)

    print("\nClustering results:")
    print(clustering_results.to_string(index=False, float_format="%.4f"))

    plot_clustering_results(clustering_results)

    best_k = int(
        clustering_results.loc[
            clustering_results["Silhouette"].idxmax(), "k"
        ]
    )

    print("Optimal number of clusters:", best_k)

    plot_clusters(X_train, best_k)


    pipeline = Pipeline([
        ("scaler", scaler),
        ("classifier", lr_model)
    ])

    Path("models").mkdir(exist_ok=True)

    joblib.dump(pipeline, "models/model.pkl")

    print("\nModel saved: models/model.pkl")