# Feature Engineering: Semiconductor Manufacturing Yield Prediction

## Overview

A feature selection and classification project that predicts Pass/Fail yield outcomes in semiconductor manufacturing. With 591 sensor features from 1,567 production entities, the focus is on identifying which signals matter most for quality control.

## Problem Statement

Semiconductor fabrication generates massive sensor data. The challenge is to build a predictive model for yield outcomes while reducing the feature space from 591 signals to a manageable, interpretable set of key predictors.

## Techniques Used

- Dimensionality reduction with PCA
- Feature selection (variance threshold, correlation analysis, recursive feature elimination)
- Multiple classifiers: Logistic Regression, SVM, KNN, XGBoost
- Handling high-dimensional sparse data
- Cross-validation and model evaluation on imbalanced data

## Tech Stack

`Python` `scikit-learn` `XGBoost` `Pandas` `NumPy` `Matplotlib` `Seaborn`

## Key Results

- Reduced 591 features to a compact set of critical sensor signals
- Comparative analysis of classifiers on high-dimensional manufacturing data
- Insights into which process parameters most impact yield
