# Breast Cancer Classification

Comparing four classifiers (KNN, SVM, Logistic Regression, Random Forest) for detecting malignant tumors from cell measurements, with a focus on the metrics that matter for clinical screening.

## Problem Statement

Given a set of measurements taken from a breast mass (radius, texture, smoothness, etc.), predict whether the mass is **malignant** or **benign**. This is a binary classification problem where the cost of different errors is asymmetric: missing a malignant tumor (a false negative) is far more dangerous than a false alarm on a benign one (a false positive).

## Dataset

The [Wisconsin Breast Cancer dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-dataset), loaded via `sklearn.datasets.load_breast_cancer()`. It contains 569 samples with 30 numeric features computed from digitized images of fine needle aspirate (FNA) biopsies, and a binary target (malignant / benign). Features are standardized, and Gaussian noise is added to simulate real-world measurement error before modeling.

## Methodology

1. Load and standardize the data, then add Gaussian noise to simulate measurement error.
2. Split into train/test sets (70/30).
3. Train four classifiers on the same split: **KNN**, **SVM** (linear kernel), **Logistic Regression**, **Random Forest**.
4. Evaluate each with accuracy, precision, recall, F1-score, and a confusion matrix.
5. Compare all four with ROC curves and AUC, treating malignant as the positive class.
6. Summarize results and recommend a model for a screening scenario.

Full analysis: [`notebooks/breast_cancer_classification.ipynb`](notebooks/breast_cancer_classification.ipynb)

## Results

| Model | Accuracy | Precision (malignant) | Recall (malignant) | F1 (malignant) | AUC |
| --- | --- | --- | --- | --- | --- |
| KNN | 0.936 | 0.933 | 0.889 | 0.911 | 0.961 |
| SVM | 0.971 | 0.953 | 0.968 | 0.961 | 0.993 |
| Logistic Regression | 0.959 | 0.952 | 0.937 | 0.944 | 0.995 |
| Random Forest | 0.924 | 0.903 | 0.889 | 0.896 | 0.985 |

![ROC curve comparison](images/roc_curve_comparison.png)

SVM and Logistic Regression lead on recall and AUC for the malignant class, with SVM also showing very close train/test accuracy (a sign it isn't overfit).

## Why recall and AUC matter more than accuracy

In a screening context, "positive" means malignant. A false positive costs some anxiety and follow-up tests; a false negative means a malignant tumor goes undetected and untreated. **Recall** on the malignant class directly measures how many true malignant cases a model catches, so it tracks the error that actually matters here — a model can post high accuracy while still missing a concerning number of malignant cases. **AUC** complements this by showing how well a model separates the two classes across all decision thresholds, not just the default 0.5 cutoff, which matters if the threshold needs to be tuned toward higher sensitivity in practice.

## How to run locally

```bash
git clone <this-repo-url>
cd breast-cancer-classification
pip install -r requirements.txt
jupyter notebook notebooks/breast_cancer_classification.ipynb
```

## Next Steps

- Validate the model ranking with cross-validation instead of a single train/test split.
- Fit the `StandardScaler` on the training split only, to avoid leakage into the test set.
- Tune the decision threshold on the best model to explicitly favor recall over precision.
- Try hyperparameter tuning (e.g. grid search) for SVM and Random Forest.
- Evaluate feature importance to identify which measurements drive predictions.
