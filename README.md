# Breast Cancer Diagnosis

## Project Overview

This project uses machine learning to classify breast tumors
as benign or malignant using numerical features computed from
digitized fine needle aspirate (FNA) images.

The project explores data preparation, exploratory data analysis,
classification, dimensionality reduction, and feature selection.

The planned classification algorithms are:

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- K-Nearest Neighbors (KNN)

Models will be evaluated using repeated stratified
cross-validation and a final held-out test set.

Because missing a malignant case is particularly costly,
malignant recall will be the primary evaluation metric.

## Dataset

**Dataset:** Breast Cancer Wisconsin (Diagnostic)

**Source:** UCI Machine Learning Repository

**Official URL:**
https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

**Original files:**
- wdbc.data
- wdbc.names

**Dataset characteristics:**
- 569 observations
- 30 numerical features
- 357 benign cases
- 212 malignant cases
- No missing values according to the original documentation

## Data Provenance and Citation

Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993).
Breast Cancer Wisconsin (Diagnostic).
UCI Machine Learning Repository.

https://doi.org/10.24432/C5DW2B

**License:** Creative Commons Attribution 4.0 International
(CC BY 4.0).

The original dataset is retained locally and is not committed
to this Git repository.

## Target Encoding

The diagnosis target is encoded as:

- Malignant (M) = 1
- Benign (B) = 0

Malignant is the positive class because identifying malignant
cases is the priority in our evaluation.

## Project Structure

```text
breast-cancer-diagnosis/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── reports/
│   └── figures/
├── scripts/
├── README.md
├── DECISIONS.md
├── requirements.txt
└── .gitignore