# Telco Customer Churn Prediction

## Project Overview
This project aims to predict whether a telecom customer is likely to leave the company (Churn) or stay, using Machine Learning classification algorithms.

The dataset used is the Telco Customer Churn dataset, which contains customer demographic information, account details, and service usage data.

---

## Dataset
- Dataset Name: Telco Customer Churn Dataset
- Number of Rows: 7043
- Number of Features: 21 original features
- Target Variable: `Churn`

---

## Data Preprocessing
The following preprocessing steps were performed:

- Handling missing values in `TotalCharges`
- Converting `TotalCharges` to numeric type
- Removing `customerID`
- Label Encoding for binary categorical variables
- One-Hot Encoding for multi-category features
- Feature Selection based on correlation analysis
- Feature Scaling using `StandardScaler`

---

## Machine Learning Models Used

The following models were trained and evaluated:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Random Forest
5. Support Vector Machine (SVM)

---

## Model Performance

| Model | Test Accuracy | Cross Validation Accuracy |
|-------|--------------|--------------------------|
| Logistic Regression | 0.8211 | 0.8042 |
| Random Forest | 0.7956 | 0.7921 |
| KNN | 0.7672 | 0.7616 |
| SVM | 0.8098 | 0.7346 |
| Decision Tree | 0.7119 | 0.7233 |

---

## Best Model
The best performing model was **Logistic Regression** with:

- Test Accuracy: **82.11%**
- Cross Validation Accuracy: **80.42%**

This indicates good generalization performance and stable results across different folds.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- YData Profiling

---

## Project Structure

```
Telco_Customer/
│
├── main.py
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── requirements.txt
├── Telco_Customer_Churn_Report.html
└── README.md
```

---

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

---
