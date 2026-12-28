# 💳 Credit Card Fraud Detection

## 🚀 Live Demo

Try the deployed application:

[Credit Card Fraud Detection App](https://credit-card-fraud-r.streamlit.app/)

## 📌 Project Overview

An end-to-end Machine Learning project that detects potentially fraudulent credit card transactions using an XGBoost classifier.

The project focuses on handling highly imbalanced data and identifying fraudulent transactions while minimizing false positives.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Matplotlib
- Seaborn
- Joblib

## 🔍 Machine Learning Workflow

1. Exploratory Data Analysis (EDA)
2. Data Preprocessing
3. Outlier Detection
4. Feature Engineering
5. Feature Scaling and Transformation
6. Handling Imbalanced Data
7. Model Training and Comparison
8. Hyperparameter Tuning
9. Cross-Validation
10. Classification Threshold Optimization
11. Model Evaluation
12. Model Deployment using Streamlit

## 🤖 Models Evaluated

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

**Final Model:** XGBoost Classifier

## 📊 Model Performance

| Metric | Score |
|---|---:|
| Precision | 0.97 |
| Recall | 0.78 |
| F1-Score | 0.86 |
| PR-AUC | 0.886 |

## 📂 Project Structure

```text
Credit_card_fraud_detection/
│
├── models/
│   ├── fraud_model.pkl
│   └── threshold.pkl
│
├── notebooks/
│   └── fraud_detection.ipynb
│
├── src/
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Run Locally

Clone the repository:

```bash
git clone https://github.com/PawanReddy08/Projects.git
```

Navigate to the project:

```bash
cd Projects/ML/Credit_card_fraud_detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## ⚠️ Disclaimer

This project is developed for educational and portfolio purposes. Model predictions indicate potential fraud and do not confirm actual fraudulent activity.
