
# Credit Card Fraud Detection

## Project Overview

This project focuses on building and evaluating machine learning models for credit card fraud detection. The goal is to identify fraudulent transactions from a highly imbalanced dataset, ensuring that legitimate transactions are not mistakenly flagged as fraudulent, and vice versa.

## Dataset

The dataset used in this project contains credit card transactions made by European cardholders in September 2013. It presents transactions that occurred over two days, with a total of 284,807 transactions, out of which 492 are fraudulent. This results in a highly imbalanced dataset where the positive class (frauds) accounts for only 0.172% of all transactions.

Due to confidentiality, the original features have been transformed using PCA, resulting in numerical input variables V1, V2, ..., V28. The only features not transformed with PCA are 'Time' (seconds elapsed between each transaction and the first transaction) and 'Amount' (transaction amount). The 'Class' feature is the response variable, taking a value of 1 for fraud and 0 otherwise.

## Key Steps and Analysis

1.  **Exploratory Data Analysis (EDA)**:
    *   Loaded the dataset and performed initial data inspection (`.info()`, `isnull().any()`).
    *   Analyzed the class distribution, confirming severe imbalance.
    *   Explored the 'Amount' and 'Time' features for both normal and fraudulent transactions to identify patterns.
    *   Generated a correlation heatmap of the features.

2.  **Data Preparation**: 
    *   To manage computational resources, a 10% sample of the original dataset was used for model training and evaluation.
    *   Features (`X`) and the target variable (`Y`, 'Class') were separated.

3.  **Unsupervised Anomaly Detection Models**:
    *   Implemented and evaluated **Isolation Forest**, **Local Outlier Factor (LOF)**, and **OneClassSVM**.
    *   Performance was assessed using accuracy, precision, recall, and F1-score, with a particular focus on the fraud class due to imbalance.

4.  **Supervised Learning Model**:
    *   A **Random Forest Classifier** was trained as a supervised learning approach.
    *   `StratifiedShuffleSplit` was used for robust train-test splitting to maintain class proportions.
    *   `class_weight='balanced'` was applied during training to address the severe class imbalance.

5.  **Model Comparison and Visualization**:
    *   All model performances were compiled and compared using a comprehensive set of metrics.
    *   Visualizations were created to highlight the differences in accuracy, precision, recall, and F1-score across all models.

## Results Summary

The Random Forest Classifier significantly outperformed the unsupervised anomaly detection models (Isolation Forest, Local Outlier Factor, and OneClassSVM) in detecting fraudulent transactions. With appropriate handling of class imbalance, the supervised model achieved superior performance, particularly in terms of Precision and F1-Score for the fraud class.

| Model                  | Accuracy | Fraud Precision | Fraud Recall | Fraud F1-Score |
|:-----------------------|:---------|:----------------|:-------------|:---------------|
| Isolation Forest       | 0.9964   | 0.20            | 0.21         | 0.20           |
| Local Outlier Factor   | 0.9955   | 0.00            | 0.00         | 0.00           |
| Support Vector Machine | 0.6380   | 0.00            | 0.42         | 0.01           |
| Random Forest          | 0.9992   | 1.00            | 0.53         | 0.70           |

## How to Run the Project

1.  **Clone the Repository**:
    ```bash
    git clone <your-repository-url>
    cd <your-repository-name>
    ```
2.  **Set up Environment**:
    It is recommended to use a virtual environment.
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```
3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
4.  **Download the Dataset**:
    *   The dataset `creditcard.csv` can be downloaded from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
    *   Place the `creditcard.csv` file in the root directory of the cloned repository, or update the `pd.read_csv()` path in the notebook.
5.  **Run the Jupyter Notebook**:
    ```bash
    jupyter notebook credit_card_fraud_detection.ipynb
    ```
    Open the `credit_card_fraud_detection.ipynb` file in your browser and run all cells sequentially to reproduce the analysis and model training.
