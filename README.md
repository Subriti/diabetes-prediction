# Prediction of Diabetes using Ensemble Techniques

Predicting diabetes onset from clinical measurements with ensemble machine-learning models (Random Forest, AdaBoost, XGBoost and Gradient Boosting) on the PIMA Indian Diabetes dataset.

📄 **Paper:** [Prediction of Diabetes using Ensemble Techniques in Machine Learning](paper/Prediction_of_Diabetes_using_Ensemble_Techniques.pdf)
📓 **Notebook:** [`notebooks/diabetes_ensemble.ipynb`](notebooks/diabetes_ensemble.ipynb) · [Open in Colab](https://colab.research.google.com/github/Subriti/diabetes-prediction/blob/main/notebooks/diabetes_ensemble.ipynb)

## Team
Course project at Wright State University (2025) by:
**Chandana Reddy Inole**, **Subriti Aryal**, **Sahithi Reddy Polakala**, and **Daniel Praveen Dola**.

## Approach
- **Data:** PIMA Indian Diabetes dataset, with 768 patient records and 8 clinical features (glucose, BMI, age, blood pressure, insulin and others).
- **Exploration:** feature distributions, pair plots and data-quality checks (e.g. physiologically impossible zero values).
- **Preprocessing:** standard scaling, a 60/40 train/test split (`random_state=42`), and class balancing with SMOTE.
- **Models:** Random Forest, AdaBoost, XGBoost and Gradient Boosting, with hyperparameter sweeps (e.g. number of trees, learning rate).
- **Output:** the best model is serialized with `pickle` for deployment.

## Results
Test set: 308 records.

| Model | Accuracy | Precision (macro) | Recall (diabetic) | F1 (diabetic) |
|---|---|---|---|---|
| **Random Forest** | **0.7727** | 0.7503 | 0.7745 | **0.6930** |
| AdaBoost | 0.7597 | 0.7419 | **0.7941** | 0.6864 |
| XGBoost | 0.7435 | 0.7261 | 0.7745 | 0.6667 |
| Gradient Boosting | 0.7273 | 0.7021 | 0.6961 | 0.6283 |

- **Random Forest** gave the most balanced performance. Its confusion matrix: 159 true negatives, 79 true positives, 47 false positives and 23 false negatives.
- **AdaBoost** had the highest recall, which matters for screening, where missing a diabetic patient is costly.
- **The most important features** were glucose, BMI and age, which is consistent with the medical literature.

> Note: precision is macro-averaged across both classes, while recall and F1 are reported for the diabetic (positive) class, as computed in the notebook.

## Running it
1. Download `diabetes.csv` from the [PIMA Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) and place it next to the notebook (or upload it in Colab).
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `notebooks/diabetes_ensemble.ipynb` and run all cells.

## Scope
This repository contains the modelling notebook (exploration, training and evaluation) and the paper. The team also built a FastAPI service (with Swagger UI) and Dask batch processing for real-time and batch inference, as described in the paper; that serving code is not included in this repository.
