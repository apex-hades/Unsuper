"""
Week 3 Task: Unsupervised Learning & Model Evaluation Pipeline
Dataset: UCI Wine Dataset (loaded via scikit-learn)
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from scipy.cluster.hierarchy import dendrogram, linkage


def main():
    os.makedirs("figures", exist_ok=True)
    sns.set_theme(style="whitegrid")

    wine = load_wine(as_frame=True)
    df = wine.frame.copy()
    df.to_csv("wine_dataset.csv", index=False)

    X = df[wine.feature_names].values
    y = df["target"].values
    target_names = list(wine.target_names)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    var_ratio = pca.explained_variance_ratio_
    cum_var = PCA(random_state=42).fit(X_scaled).explained_variance_ratio_.cumsum()

    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(cum_var) + 1), cum_var * 100, marker="o", color="#1f4e79", linewidth=2)
    plt.axhline(y=90, color="#c00000", linestyle="--", label="90% Variance Threshold")
    plt.title("PCA Cumulative Explained Variance", fontsize=12, fontweight="bold")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Variance Explained (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/fig1_pca_variance.png", dpi=200)
    plt.close()

    # K-Means Elbow & Silhouette
    ks = range(2, 10)
    inertias, sil_scores = [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(list(ks), inertias, marker="o", color="#2e75b6", linewidth=2)
    axes[0].set_title("Elbow Method (Inertia vs. K)", fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[1].plot(list(ks), sil_scores, marker="s", color="#385723", linewidth=2)
    axes[1].set_title("Silhouette Score vs. K", fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    plt.tight_layout()
    plt.savefig("figures/fig2_kmeans_elbow_silhouette.png", dpi=200)
    plt.close()

    # Final Clustering (K=3)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    km_labels = kmeans.fit_predict(X_scaled)
    agg = AgglomerativeClustering(n_clusters=3, linkage="ward")
    agg_labels = agg.fit_predict(X_scaled)

    print(f"K-Means (K=3) -> Silhouette: {silhouette_score(X_scaled, km_labels):.4f}, "
          f"Davies-Bouldin: {davies_bouldin_score(X_scaled, km_labels):.4f}, "
          f"ARI: {adjusted_rand_score(y, km_labels):.4f}")
    print(f"Hierarchical (K=3) -> Silhouette: {silhouette_score(X_scaled, agg_labels):.4f}, "
          f"Davies-Bouldin: {davies_bouldin_score(X_scaled, agg_labels):.4f}, "
          f"ARI: {adjusted_rand_score(y, agg_labels):.4f}")

    # Dendrogram
    plt.figure(figsize=(8.5, 4.2))
    Z = linkage(X_scaled, method="ward")
    dendrogram(Z, truncate_mode="lastp", p=25, leaf_rotation=90, leaf_font_size=8, color_threshold=18)
    plt.title("Hierarchical Clustering Dendrogram (Ward Linkage, Truncated)", fontsize=12, fontweight="bold")
    plt.xlabel("Cluster Index / (Cluster Size)")
    plt.ylabel("Ward Distance")
    plt.tight_layout()
    plt.savefig("figures/fig3_hierarchical_dendrogram.png", dpi=200)
    plt.close()

    # PCA Cluster Comparison
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=km_labels, cmap="viridis", s=30, alpha=0.85)
    axes[0].set_title("K-Means (K=3)", fontsize=10, fontweight="bold")
    axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=agg_labels, cmap="plasma", s=30, alpha=0.85)
    axes[1].set_title("Hierarchical Ward (K=3)", fontsize=10, fontweight="bold")
    axes[2].scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="Set1", s=30, alpha=0.85)
    axes[2].set_title("Ground-Truth Classes", fontsize=10, fontweight="bold")
    for ax in axes:
        ax.set_xlabel(f"PC1 ({var_ratio[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({var_ratio[1]*100:.1f}%)")
    plt.tight_layout()
    plt.savefig("figures/fig4_cluster_comparison_pca.png", dpi=200)
    plt.close()

    # Supervised Evaluation & Hyperparameter Tuning
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_cv = cross_val_score(LogisticRegression(max_iter=1000, random_state=42), X_train, y_train, cv=cv, scoring="f1_macro")
    rf_cv = cross_val_score(RandomForestClassifier(random_state=42), X_train, y_train, cv=cv, scoring="f1_macro")
    print(f"Logistic Regression 5-Fold CV Macro F1: {lr_cv.mean():.4f} +/- {lr_cv.std():.4f}")
    print(f"Random Forest (Base) 5-Fold CV Macro F1: {rf_cv.mean():.4f} +/- {rf_cv.std():.4f}")

    param_grid = {
        "n_estimators": [50, 100, 150],
        "max_depth": [None, 4, 8],
        "min_samples_split": [2, 5],
    }
    grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid=param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    grid.fit(X_train, y_train)
    best_rf = grid.best_estimator_
    print("Best RF Params:", grid.best_params_)
    print(f"Best CV Macro F1: {grid.best_score_:.4f}")

    y_pred = best_rf.predict(X_test)
    y_prob = best_rf.predict_proba(X_test)
    print("\nTest Classification Report:\n", classification_report(y_test, y_pred, target_names=target_names))
    print(f"Macro One-vs-Rest ROC-AUC: {roc_auc_score(y_test, y_prob, multi_class='ovr', average='macro'):.4f}")

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5.5, 4.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names)
    plt.title("Confusion Matrix (Tuned Random Forest)", fontsize=11, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("figures/fig5_confusion_matrix.png", dpi=200)
    plt.close()

    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    plt.figure(figsize=(6.5, 4.5))
    for i, col in enumerate(["#1f4e79", "#385723", "#c00000"]):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
        plt.plot(fpr, tpr, color=col, lw=2, label=f"{target_names[i]} (AUC = {auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    plt.title("One-vs-Rest ROC Curves", fontsize=11, fontweight="bold")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("figures/fig6_roc_auc_curves.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
