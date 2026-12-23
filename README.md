# Week 3 Task: Unsupervised Learning & Model Evaluation

This repository contains the complete code, dataset, generated visualizations, and Word report for the **Week 3: Unsupervised Learning & Model Evaluation** task.

## Project Structure
- `week3_pipeline.py` — End-to-end Python script covering preprocessing, PCA, K-Means, Hierarchical Clustering, Stratified 5-Fold Cross-Validation, GridSearchCV tuning, Confusion Matrix, and ROC-AUC analysis.
- `wine_dataset.csv` — UCI Wine Dataset (178 samples, 13 numeric features, 3 classes).
- `Week3_Unsupervised_Learning_and_Model_Evaluation_Report.docx` — Full formatted Word report with embedded charts, metric tables, and analysis.
- `figures/` — High-resolution PNG visualizations produced by the pipeline.
- `report_description.txt` — Submission description (200+ words).
- `requirements.txt` — Python dependencies.

## How to Run
```bash
pip install -r requirements.txt
python week3_pipeline.py
```

## Key Results Summary
- **PCA (2 components):** Retains 55.41% of total variance (PC1: 36.2%, PC2: 19.2%).
- **K-Means (K=3):** Silhouette = `0.2849`, Davies-Bouldin = `1.3892`, ARI = `0.8975`.
- **Hierarchical Ward (K=3):** Silhouette = `0.2774`, Davies-Bouldin = `1.4186`, ARI = `0.7899`.
- **5-Fold Stratified CV (Macro F1):** Logistic Regression `0.9854 ± 0.0180`, Random Forest (Base) `0.9854 ± 0.0292`.
- **Tuned Random Forest (Test Set):** Accuracy `1.0000`, Macro F1 `1.0000`, Macro One-vs-Rest ROC-AUC `1.0000`.
