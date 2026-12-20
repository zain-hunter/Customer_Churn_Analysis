# Customer Churn Prediction System Using Machine Learning

This project was developed as an Artificial Intelligence final project for the Honehar Program.

## Project Overview

The project studies customer information from a telecom company and predicts whether a customer is likely to stop using the service. The notebook follows a complete basic machine learning workflow: data exploration, cleaning, preprocessing, model training, evaluation, and comparison.

## Problem Statement

Customer churn can affect revenue and the cost of customer acquisition. This project uses customer account and service information to classify a customer as likely to churn (`Yes`) or not likely to churn (`No`). The goal is to support earlier retention decisions.

## Project Objectives

- Understand the structure and quality of the Telco Customer Churn dataset.
- Clean missing values and prepare the data for machine learning.
- Build and compare Logistic Regression and K-Nearest Neighbors models.
- Evaluate both models using accuracy, precision, recall, F1-score, confusion matrices, and ROC-AUC.
- Study overfitting, underfitting, and generalization using training and testing results.

## Dataset Description

The project uses `dataset/Telco-Customer-Churn.csv`.

- 7,043 customer records
- 21 columns
- Target column: `Churn`
- Target distribution: 5,174 `No` and 1,869 `Yes`
- No duplicate records
- 11 blank `TotalCharges` entries, which were converted to numeric values and filled with 0 because the affected customers had zero tenure

The source is the widely used [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), commonly available through Kaggle. The project uses the CSV copy included in this repository.

## Technologies and Libraries Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Machine Learning Algorithms

### Logistic Regression

Logistic Regression was used as a binary classification model to estimate the probability of customer churn. It provides a simple baseline that is useful for interpretation.

### K-Nearest Neighbors (KNN)

KNN was trained with five neighbors and Euclidean distance. It classifies a customer by comparing the customer with nearby records in the processed training data.

Both models use the same 80% training and 20% testing split and the same encoded and scaled features.

## Project Workflow

1. Loaded the CSV dataset.
2. Examined the columns, data types, target distribution, missing values, and duplicate records.
3. Completed exploratory data analysis with charts and descriptive statistics.
4. Converted `TotalCharges` to numeric format and handled 11 missing values.
5. Kept `customerID` for reference and excluded it from model features.
6. Applied one-hot encoding to categorical columns.
7. Applied standard scaling to numerical columns.
8. Split the data using a stratified 80/20 train-test split with `random_state=42`.
9. Trained Logistic Regression and KNN.
10. Compared testing and training performance.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC

For this project, `Yes` is considered the positive churn class.

## Model Performance Summary

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8055 | 0.6572 | 0.5588 | 0.6040 |
| KNN | 0.7637 | 0.5527 | 0.5749 | 0.5636 |

Logistic Regression has higher accuracy, precision, and F1-score. KNN has higher recall, so it identifies slightly more actual churn customers in this test set.

The training and testing comparison also shows that Logistic Regression generalizes more consistently. Logistic Regression has a testing F1-score of 0.6040 and an F1-score training-testing gap of 0.0038. KNN has a testing F1-score of 0.5636 and a larger gap of 0.1177.

The full comparison table is available in [model_evaluation_summary.csv](visualizations/model_evaluation_summary.csv).

## Important Visualizations

- [Customer Churn Distribution](visualizations/churn_distribution.png)
- [Numerical Feature Histograms](visualizations/numerical_feature_histograms.png)
- [Categorical Feature Distributions](visualizations/categorical_feature_distributions.png)
- [Numerical Feature Correlation Heatmap](visualizations/numerical_feature_correlation_heatmap.png)
- [Logistic Regression Confusion Matrix](visualizations/logistic_regression_confusion_matrix.png)
- [KNN Confusion Matrix](visualizations/knn_confusion_matrix.png)
- [Model Performance Comparison](visualizations/model_performance_comparison.png)
- [ROC Curve Comparison](visualizations/roc_curve_comparison.png)
- [Logistic Regression Training vs Testing Accuracy](visualizations/logistic_training_vs_testing_accuracy.png)
- [KNN Training vs Testing Accuracy](visualizations/knn_training_vs_testing_accuracy.png)
- [Training vs Testing F1-score Comparison](visualizations/training_vs_testing_f1_comparison.png)
- [Model Evaluation Summary](visualizations/model_evaluation_summary.png)

## Project Folder Structure

```text
Customer-Churn-Prediction/
|-- dataset/
|   `-- Telco-Customer-Churn.csv
|-- notebooks/
|   `-- Customer_Churn_Analysis.ipynb
|-- visualizations/
|-- README.md
`-- requirements.txt
```

## Installation Instructions

Open a terminal in the project folder and run:

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
venv\Scripts\Activate.ps1
```

Activate it on macOS or Linux:

```bash
source venv/bin/activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## How to Run the Project

1. Activate the virtual environment.
2. Install the packages from `requirements.txt`.
3. Start Jupyter Notebook:

```bash
jupyter notebook
```

4. Open `notebooks/Customer_Churn_Analysis.ipynb`.
5. Select **Restart & Run All** to execute the complete notebook in order.

## Key Findings

- The dataset is imbalanced, with more `No` responses than `Yes` responses.
- `TotalCharges` needed numeric conversion and contained 11 blank values.
- Logistic Regression achieved better accuracy, precision, and F1-score on the test set.
- KNN achieved slightly higher recall and may identify more actual churn customers.
- Logistic Regression showed a smaller training-testing F1-score gap, indicating more consistent generalization in this project.

## Limitations

- The original 80/20 split was used without cross-validation.
- The dataset has more non-churn customers, which can affect recall and precision.
- The KNN model uses `K=5` without hyperparameter tuning.
- The results describe this dataset and may not represent every real customer population.

## Future Improvements

- Test several values of `K` for KNN.
- Tune Logistic Regression regularization settings.
- Apply cross-validation and class balancing methods.
- Compare additional models.
- Study the most useful features and test the model on newer customer data.
