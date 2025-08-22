import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv("student_data.csv")

X = df[['hours_studied', 'attendance']]
y_score = df['score']
y_passed = df['passed']

X_train, X_test, y_train, y_test = train_test_split(X, y_score, test_size=0.2, random_state=42)
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)
y_pred = lin_reg.predict(X_test)

print("\nLinear Regression Evaluation:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R²:", r2_score(y_test, y_pred))

X_train, X_test, y_train, y_test = train_test_split(X, y_passed, test_size=0.2, random_state=42)
log_reg = LogisticRegression()
log_reg.fit(X_train, y_train)
y_pred_class = log_reg.predict(X_test)

print("\nLogistic Regression Evaluation:")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_class))
print("Accuracy:", accuracy_score(y_test, y_pred_class))
print("Precision:", precision_score(y_test, y_pred_class))
print("Recall:", recall_score(y_test, y_pred_class))
print("F1-Score:", f1_score(y_test, y_pred_class))

print("\n--- REPORT ---")
print("Linear Regression explains score variance (R²).")
print("Logistic Regression predicts pass/fail outcome.")

lin_importance = pd.DataFrame({'Feature': X.columns, 'Coef': lin_reg.coef_})
print("\nLinear Regression Feature Influence:\n", lin_importance)

log_importance = pd.DataFrame({'Feature': X.columns, 'Coef': log_reg.coef_[0]})
print("\nLogistic Regression Feature Influence:\n", log_importance)

print("\nLimitations: Small dataset, linear assumptions, no feature scaling.")
print("Improvements: Try Polynomial features, Regularization, or Ensemble methods.")
