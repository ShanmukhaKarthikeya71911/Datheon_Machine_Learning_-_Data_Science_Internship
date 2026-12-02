# Datheon Machine Learning & Data Science Internship

**Intern:** Shanmukha Karthikeya  
**Organization:** Datheon  
**Program:** Machine Learning & Data Science Internship  
**Projects:** 4

---

## About This Repository

This repository contains four machine learning and data science projects completed as part of the Datheon Internship.

The projects demonstrate practical implementation of classification, regression, ensemble learning, and Natural Language Processing (NLP) using Python.

The work covers data exploration, preprocessing, feature engineering, model training, evaluation, visualization, and prediction.

## Projects Overview

| No. | Project | Domain | Algorithms |
|---|---|---|---|
| 1 | Iris Flower Classification | Classification | Logistic Regression, Decision Tree |
| 2 | California Housing Price Prediction | Regression | OLS, Ridge, Lasso |
| 3 | Predictive Customer Churn Classifier | Classification | Random Forest, XGBoost |
| 4 | NLP Sentiment Classification on Customer Reviews (TF-IDF) | NLP / Classification | Multinomial Naive Bayes, Logistic Regression |

---

# Project 1: Iris Flower Classification

## Objective

Develop a machine learning classification system to predict the species of an Iris flower using sepal and petal measurements.

## Dataset

The Iris dataset contains three flower species:

- Iris Setosa
- Iris Versicolor
- Iris Virginica

The dataset contains four numerical features:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

After removing one duplicate record, 149 records remained.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Workflow

1. Dataset loading and inspection.
2. Data cleaning and duplicate removal.
3. Exploratory Data Analysis.
4. Feature scaling using StandardScaler.
5. Stratified train-test split.
6. Model training and prediction.
7. Model evaluation.
8. Visualization and decision boundary analysis.

## Models Implemented

- Logistic Regression
- Decision Tree Classifier

## Model Evaluation

| Metric | Logistic Regression | Decision Tree |
|---|---:|---:|
| Accuracy | 93.33% | 93.33% |
| Precision | 93.33% | 93.33% |
| Recall | 93.33% | 93.33% |
| F1-score | 93.33% | 93.33% |

Both models achieved identical scores on the test set.

---

# Project 2: California Housing Price Prediction

## Objective

Build regression models to predict median house values using the California Housing dataset.

The project investigates relationships between housing characteristics and median house values and compares ordinary least squares regression with regularized regression methods.

## Dataset

The dataset contains 20,640 records and 10 original columns.

### Features

- Longitude
- Latitude
- Housing Median Age
- Total Rooms
- Total Bedrooms
- Population
- Households
- Median Income
- Ocean Proximity

**Target variable:** `median_house_value`

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Statsmodels

## Workflow

1. Dataset loading and inspection.
2. Missing-value and duplicate analysis.
3. Zero-value and negative-value checks.
4. Outlier detection using the IQR method.
5. Exploratory Data Analysis and correlation analysis.
6. Multicollinearity analysis using Variance Inflation Factor (VIF).
7. Feature engineering.
8. Train-test splitting (80:20).
9. Missing-value imputation and feature scaling.
10. Categorical feature encoding using OneHotEncoder.
11. OLS Linear Regression model training.
12. Ridge and Lasso hyperparameter tuning using GridSearchCV.
13. Model comparison using regression evaluation metrics.
14. Residual analysis and coefficient analysis.
15. Final model selection and sample predictions.

## Feature Engineering

The following features were created:

- `rooms_per_household`
- `bedrooms_per_room`
- `population_per_household`
- `rooms_per_bedroom`
- `income_rooms_interaction`

## Models Implemented

- Ordinary Least Squares (OLS) Linear Regression
- Ridge Regression (L2 Regularization)
- Lasso Regression (L1 Regularization)

## Model Evaluation

| Model | RMSE | MAE | R² Score |
|---|---:|---:|---:|
| OLS Linear Regression | 68,864.89 | 49,662.87 | 0.6381 |
| Ridge Regression | 68,873.69 | 49,669.55 | 0.6380 |
| Lasso Regression | 68,869.68 | 49,665.72 | 0.6380 |

*RMSE and MAE are expressed in dollars.*

### Hyperparameter Tuning

- Best Ridge alpha: `1.0`
- Best Lasso alpha: `3.1623`

### Final Result

**OLS Linear Regression** achieved the lowest test RMSE of **$68,864.89**, with an MAE of **$49,662.87** and an R² score of **0.6381**.

It was selected as the best model among the three evaluated models based on test RMSE.

---

# Project 3: Predictive Customer Churn Classifier (Random Forest & XGBoost)

## Objective

Develop a machine learning classification system to predict whether a telecom customer is likely to leave the service.

The project compares Random Forest and XGBoost, with particular attention to class imbalance and identifying customers who are likely to churn.

## Dataset

The project uses a telecom customer churn dataset containing 7,043 customer records.

### Target Variable

`Churn`

- No: 0
- Yes: 1

The dataset contains numerical and categorical customer information, including:

- Customer tenure
- Monthly Charges
- Total Charges
- Contract type
- Internet service
- Online security
- Tech support
- Payment method
- Other customer service attributes

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost

## Workflow

1. Dataset loading and inspection.
2. Exploratory Data Analysis.
3. Customer churn distribution analysis.
4. Feature and target preparation.
5. Numerical and categorical feature identification.
6. Train-test splitting using stratification.
7. Missing-value imputation.
8. Categorical encoding using OneHotEncoder.
9. Class imbalance handling.
10. Random Forest model training.
11. XGBoost model training.
12. Five-fold stratified cross-validation.
13. Model evaluation and comparison.
14. ROC curve and confusion matrix analysis.
15. Feature importance analysis.
16. XGBoost classification threshold optimization.

## Models Implemented

### Random Forest

An ensemble learning algorithm that combines multiple decision trees. The implementation uses 300 trees and balanced class weights.

### XGBoost

A gradient boosting algorithm implemented with 300 boosting trees, maximum tree depth of 4, learning rate of 0.05, and class imbalance adjustment through `scale_pos_weight`.

## Model Evaluation — Default Threshold (0.50)

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| Accuracy | 78.14% | 75.94% |
| Precision | 61.70% | 53.22% |
| Recall | 46.52% | 77.27% |
| F1-score | 53.05% | 63.03% |
| Test ROC-AUC | 0.8224 | 0.8414 |
| Mean CV ROC-AUC | 0.8212 | 0.8431 |

### Model Comparison

- Random Forest achieved higher accuracy and precision.
- XGBoost achieved higher recall and F1-score.
- XGBoost also achieved a higher test ROC-AUC and mean cross-validation ROC-AUC.

For identifying more customers who may churn, XGBoost showed stronger recall at the default 0.50 threshold.

## XGBoost Threshold Optimization

The classification threshold was examined using validation data, and a threshold of 0.60 was selected for further evaluation.

| Metric | Threshold 0.50 | Threshold 0.60 |
|---|---:|---:|
| Accuracy | 75.94% | 77.36% |
| Precision | 53.22% | 56.04% |
| Recall | 77.27% | 68.18% |
| F1-score | 63.03% | 61.52% |

The ROC-AUC remained **0.8414**, because ROC-AUC is calculated from the predicted probabilities rather than a single classification threshold.

### Final Observation

Increasing the threshold to 0.60 improved accuracy and precision but reduced recall and F1-score. The threshold choice therefore depends on the business priority: catching more potential churners or reducing false churn alerts.

---

# Project 4: NLP Sentiment Classification on Customer Reviews (TF-IDF)

## Objective

Build a Natural Language Processing system to classify customer reviews into two sentiment categories:

- Positive
- Negative

The project uses TF-IDF feature extraction and supervised machine learning algorithms.

## Dataset

The Datheon-provided dataset contains 10 customer reviews.

### Original Sentiment Distribution

- Positive: 5
- Negative: 4
- Neutral: 1

The neutral record was excluded because the project implements binary classification.

**Final dataset: 9 reviews — 5 positive and 4 negative.**

## Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Matplotlib
- Seaborn

## Workflow

1. Dataset loading and inspection.
2. Sentiment distribution analysis.
3. Text cleaning and normalization.
4. Tokenization.
5. Stopword removal while preserving negation words.
6. Lemmatization.
7. TF-IDF feature extraction.
8. Train-test splitting.
9. Multinomial Naive Bayes training.
10. Logistic Regression training.
11. Model evaluation and comparison.
12. Custom sentiment prediction function.

## Models Implemented

- Multinomial Naive Bayes
- Logistic Regression

## Model Evaluation

| Metric | Naive Bayes | Logistic Regression |
|---|---:|---:|
| Accuracy | 50% | 50% |
| Precision | 50% | 50% |
| Recall | 100% | 100% |
| F1-score | 66.7% | 66.7% |

Both models produced identical evaluation scores on the two-record test set.

## Custom Prediction

A custom Python function named `predict_sentiment()` was implemented to accept new customer reviews and generate predictions using both trained models.

## Limitations

The dataset is extremely small, with only 9 records available for binary classification and only 2 records in the test set.

The results demonstrate the implementation workflow but cannot establish reliable real-world model performance. A larger and more diverse dataset is required for meaningful evaluation.

---

# Skills and Knowledge Gained

Through these four projects, I gained practical experience in:

- Python programming for data science.
- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Data visualization.
- Feature engineering.
- Missing-value imputation.
- Feature scaling and categorical encoding.
- Classification and regression.
- Ensemble learning.
- Random Forest and XGBoost.
- Natural Language Processing.
- TF-IDF feature extraction.
- Hyperparameter tuning.
- Cross-validation.
- Model evaluation and comparison.
- Classification threshold optimization.
- Regression residual analysis.
- Prediction using trained machine learning models.

## Tools and Technologies

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost |
| Statistical Analysis | Statsmodels |
| NLP | NLTK, TF-IDF |
| Development Environment | Google Colab |
| Version Control | Git and GitHub |

## Repository Structure

```text
Datheon_Machine_Learning_Data_Science_Internship/
│
├── README.md
│
├── Project_1_Iris_Flower_Classification/
│   └── Iris_Flower_Classification.ipynb
│
├── Project_2_California_Housing_Regression/
│   └── Datheon_California_Housing_Regression.ipynb
│
├── Project_3_Telecom_Customer_Churn/
│   └── Datheon_Telecom_Customer_Churn_Prediction.ipynb
│
└── Project_4_NLP_Sentiment_Classification/
    └── NLP_Sentiment_Classification_Customer_Reviews_TFIDF.ipynb
```

*The folder structure is a suggested organization. Use the actual filenames when uploading.*

## Conclusion

These four projects provided practical experience with different machine learning and data science applications.

The work covered classification of Iris flower species, regression-based housing price prediction, telecom customer churn classification, and NLP-based customer review sentiment analysis.

Together, the projects demonstrate an end-to-end understanding of data preparation, feature engineering, model development, evaluation, comparison, and prediction using Python.

---

## Author

**Shanmukha Karthikeya**

Machine Learning & Data Science Intern  
Datheon

GitHub: https://github.com/ShanmukhaKarthikeya71911/Datheon_Machine_Learning_-_Data_Science_Internship.git

---

*This repository is intended for educational and internship project demonstration purposes.*
