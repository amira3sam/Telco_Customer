import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from ydata_profiling import ProfileReport
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

df.shape

df.info()

from ydata_profiling import ProfileReport

profile = ProfileReport(df, title="Telco Customer Churn Report")

profile.to_file("Telco_Customer_Churn_Report.html")
df["TotalCharges"].head(10)

df["TotalCharges"].unique()

df[df["TotalCharges"].str.strip() == ""]

df["TotalCharges"] = df["TotalCharges"].replace(" ", 0)

df["TotalCharges"] = df["TotalCharges"].astype(float)

df.dtypes

df.drop("customerID", axis=1, inplace=True)

df.columns

le = LabelEncoder()

binary_cols = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "Churn"
]

for col in binary_cols:
    df[col] = le.fit_transform(df[col])

categorical_cols = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod"
]

df = pd.get_dummies(
    df,
    columns=categorical_cols,
    drop_first=True,
    dtype=int
)

df.head()

print(df.shape)

corr = df.corr(numeric_only=True)

plt.figure(figsize=(18,12))
sns.heatmap(corr, cmap="coolwarm")
plt.savefig("correlation_heatmap.png")
plt.close()
corr["Churn"].sort_values(ascending=False)

drop_cols = [
    "gender",
    "PhoneService",
    "MultipleLines_No phone service"
]

df.drop(drop_cols, axis=1, inplace=True)

X = df.drop("Churn", axis=1)
y = df["Churn"]

print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=3000)

log_model.fit(X_train, y_train)

y_pred_log = log_model.predict(X_test)

print("Accuracy:",
      accuracy_score(y_test, y_pred_log))

confusion_matrix(y_test, y_pred_log)

print(classification_report(y_test, y_pred_log))

from sklearn.neighbors import KNeighborsClassifier

knn_model = KNeighborsClassifier(n_neighbors=5)

knn_model.fit(X_train, y_train)

y_pred_knn = knn_model.predict(X_test)

print("KNN Accuracy:",
      accuracy_score(y_test, y_pred_knn))

print(classification_report(y_test, y_pred_knn))

dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train, y_train)

y_pred_dt = dt_model.predict(X_test)

print("Decision Tree Accuracy:",
      accuracy_score(y_test, y_pred_dt))

print(confusion_matrix(y_test, y_pred_dt))

print(classification_report(y_test, y_pred_dt))

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

print("Random Forest Accuracy:",
      accuracy_score(y_test, y_pred_rf))

print(confusion_matrix(y_test, y_pred_rf))

print(classification_report(y_test, y_pred_rf))

from sklearn.svm import SVC

svm_model = SVC()

svm_model.fit(X_train, y_train)

y_pred_svm = svm_model.predict(X_test)

print("SVM Accuracy:",
      accuracy_score(y_test, y_pred_svm))

print(confusion_matrix(y_test, y_pred_svm))

print(classification_report(y_test, y_pred_svm))

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "KNN",
        "Decision Tree",
        "Random Forest",
        "SVM"
    ],

    "Accuracy": [
        accuracy_score(y_test, y_pred_log),
        accuracy_score(y_test, y_pred_knn),
        accuracy_score(y_test, y_pred_dt),
        accuracy_score(y_test, y_pred_rf),
        accuracy_score(y_test, y_pred_svm)
    ]
})


results.sort_values(
    by="Accuracy",
    ascending=False
)

from sklearn.model_selection import cross_val_score

X_scaled = scaler.fit_transform(X)

log_cv = cross_val_score(
    LogisticRegression(max_iter=3000),
    X,
    y,
    cv=5
)

print(log_cv)
print("Logistic Regression CV:",
      log_cv.mean())

X_scaled = scaler.fit_transform(X)

knn_cv = cross_val_score(
    KNeighborsClassifier(n_neighbors=5),
    X,
    y,
    cv=5
)

print(knn_cv)

print("KNN CV:",
      knn_cv.mean())

X_scaled = scaler.fit_transform(X)

dt_cv = cross_val_score(
    DecisionTreeClassifier(random_state=42),
    X,
    y,
    cv=5
)

print(dt_cv)

print("Decision Tree CV:",
      dt_cv.mean())

X_scaled = scaler.fit_transform(X)

rf_cv = cross_val_score(
    RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    X,
    y,
    cv=5
)

print(rf_cv)

print("Random Forest CV:",
      rf_cv.mean())

X_scaled = scaler.fit_transform(X)

svm_cv = cross_val_score(
    SVC(),
    X,
    y,
    cv=5
)

print(svm_cv)

print("SVM CV:",
      svm_cv.mean())

final_results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "KNN",
        "Decision Tree",
        "Random Forest",
        "SVM"
    ],

    "Test Accuracy": [
        accuracy_score(y_test, y_pred_log),
        accuracy_score(y_test, y_pred_knn),
        accuracy_score(y_test, y_pred_dt),
        accuracy_score(y_test, y_pred_rf),
        accuracy_score(y_test, y_pred_svm)
    ],

    "CV Accuracy": [
        log_cv.mean(),
        knn_cv.mean(),
        dt_cv.mean(),
        rf_cv.mean(),
        svm_cv.mean()
    ]
})


final_results.sort_values(
    by="CV Accuracy",
    ascending=False
)

