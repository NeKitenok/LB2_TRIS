import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def analyze_clusters(X):
    """Досліджує кластеризацію K-means для k від 2 до 20."""
    results = []

    for k in range(2, 21):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X)

        results.append({
            "k": k,
            "Inertia": model.inertia_,
            "Silhouette": silhouette_score(X, labels)
        })

    return pd.DataFrame(results)

def plot_clustering_results(results):
    """Будує графік методу ліктя та Silhouette Score."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(results["k"], results["Inertia"], marker="o")
    axes[0].set_title("Elbow method")
    axes[0].set_xlabel("Number of clusters")
    axes[0].set_ylabel("Inertia")
    axes[0].set_xticks(results["k"])
    axes[0].grid(True)

    axes[1].plot(results["k"], results["Silhouette"], marker="o")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Number of clusters")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(results["k"])
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

def plot_clusters(X, k):
    """Візуалізує результати K-means у двовимірному просторі PCA."""
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    plt.figure(figsize=(10, 7))

    scatter = plt.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=labels,
        cmap="tab10",
        s=20,
        alpha=0.7
    )

    plt.colorbar(scatter, label="Cluster", ticks=range(k))
    plt.title(f"K-means clustering (k={k})")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.tight_layout()
    plt.show()