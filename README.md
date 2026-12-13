# Early Prediction of Student Dropout

Course project for CS6140 Machine Learning (Prof. Ehsan Elhamifar), Northeastern University, Fall 2026.

**Team:** Prateek Das, Raisa Vikas Furtado

## Overview

We predict whether a student will **drop out**, **stay enrolled**, or **graduate** using the UCI [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) dataset (4,424 students, 36 features). We compare four classifiers and then ask how early in a student's degree dropout can be predicted reliably.

## Dataset

The data is downloaded automatically through the `ucimlrepo` package (dataset id 697), so nothing needs to be downloaded by hand.

| Class    | Share of students |
|----------|-------------------|
| Graduate | 49.9%             |
| Dropout  | 32.1%             |
| Enrolled | 17.9%             |

There are no missing values. Features cover demographics, socioeconomic background, enrollment details, and academic results for the first two semesters.

## Method

- **Split:** stratified 80/20 train/test split (seed 42)
- **Preprocessing:** one hot encoding for categorical features, standard scaling for numeric features, binary features passed through. All of it runs inside a scikit-learn `Pipeline`, so nothing leaks from the validation folds.
- **Tuning:** 5 fold stratified `GridSearchCV`, optimizing macro F1
- **Class imbalance:** balanced class weights for every model
- **Models:**
  - Logistic Regression
  - SVM with RBF kernel
  - Random Forest
  - PyTorch MLP (wrapped as a scikit-learn estimator, with class weighted cross entropy and early stopping on a held out 15% of each training fold)

## Results

### All features (enrollment + semesters 1 and 2)

| Model               | CV macro F1 | Test macro F1 | Test accuracy | F1 Dropout | F1 Enrolled | F1 Graduate | Dropout recall |
|---------------------|-------------|---------------|---------------|------------|-------------|-------------|----------------|
| Logistic Regression | 0.717       | 0.700         | 0.737         | 0.753      | 0.515       | 0.832       | 0.687          |
| SVM (RBF)           | 0.721       | 0.705         | 0.742         | 0.747      | 0.530       | 0.838       | 0.665          |
| Random Forest       | 0.717       | 0.714         | 0.766         | 0.773      | 0.509       | 0.859       | 0.732          |
| MLP                 | 0.722       | 0.699         | 0.740         | 0.750      | 0.509       | 0.837       | 0.694          |

All four models perform within about 0.015 macro F1 of each other on the test set. **Enrolled** is the hardest class to predict for every model.

### How early can dropout be predicted?

Test macro F1 by the information available at prediction time:

| Features available     | Logistic Regression | SVM (RBF) | Random Forest | MLP   |
|------------------------|---------------------|-----------|---------------|-------|
| Enrollment only        | 0.555               | 0.527     | 0.560         | 0.550 |
| + Semester 1           | 0.673               | 0.669     | 0.663         | 0.671 |
| + Semesters 1 and 2    | 0.700               | 0.705     | 0.714         | 0.699 |

Most of the predictive signal comes from first semester academic results. Adding the second semester helps less.

## Repository structure

```
.
├── dropout_prediction.ipynb   # full pipeline: data, models, tuning, evaluation, plots
├── results/
│   ├── full_features_summary.csv
│   └── early_prediction.csv
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/prateekdas7/student-dropout-prediction.git
cd student-dropout-prediction
pip install -r requirements.txt
jupyter notebook dropout_prediction.ipynb
```

Run all cells in order. The full notebook repeats the grid search for each of the three feature sets, so expect it to take a while on CPU.

## Dataset citation

Realinho, V., Vieira Martins, M., Machado, J., and Baptista, L. (2021). Predict Students' Dropout and Academic Success. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89
