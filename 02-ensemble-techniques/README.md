# Ensemble Techniques: Telecom Customer Churn Prediction

## Overview

An ensemble learning project that predicts customer churn for a telecom company, enabling proactive retention strategies. Compares bagging, boosting, and stacking approaches to identify the best-performing model.

## Problem Statement

Using historical customer data (services subscribed, account info, demographics), predict which customers are likely to churn and identify the key drivers of attrition.

## Techniques Used

- Random Forest, Bagging Classifier, Gradient Boosting, XGBoost
- Feature importance and SHAP-style analysis
- Handling class imbalance
- Hyperparameter tuning with GridSearchCV
- Model stacking and comparison

## Tech Stack

`Python` `scikit-learn` `XGBoost` `Pandas` `NumPy` `Matplotlib` `Seaborn`

## Key Results

- Identified top features driving customer churn (contract type, tenure, monthly charges)
- Ensemble methods significantly outperformed individual classifiers
- Actionable insights for customer retention strategy
