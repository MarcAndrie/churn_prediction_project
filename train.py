import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
# pyrefly: ignore [missing-import]
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import joblib

# 1. Load the data
X = pd.read_csv('X_train_ready.csv')
y = pd.read_csv('y_train_ready.csv')

# y is loaded as a DataFrame, we need to convert it to a 1D Series (a single list of numbers)
y = y.squeeze() 

# 2. Split the data
# We hide 20% of the data from the AI so we can use it to test it later.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train the Baseline Model (Logistic Regression)
# This is an older, simpler math equation
print("Training Baseline Model...")
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

# 4. Train the Advanced Model (XGBoost)
# This builds hundreds of decision trees and combines their answers
print("Training Advanced XGBoost Model...")
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train, y_train)

# 5. Let's see how they did on the "Hidden" Test Data!
lr_predictions = lr_model.predict(X_test)
xgb_predictions = xgb_model.predict(X_test)

print("\n--- Accuracy Scores ---")
print(f"Logistic Regression: {accuracy_score(y_test, lr_predictions) * 100:.2f}%")
print(f"XGBoost: {accuracy_score(y_test, xgb_predictions) * 100:.2f}%")

# 6. Save the winning model to your hard drive so we can use it in the dashboard
joblib.dump(xgb_model, 'xgboost_churn_model.pkl')
print("\nXGBoost Model successfully saved as xgboost_churn_model.pkl!")

from sklearn.metrics import classification_report
import shap
import matplotlib.pyplot as plt

print("\n--- Detailed Business Evaluation ---")
# This prints out Precision, Recall, and F1-Score
print(classification_report(y_test, xgb_predictions))

print("\nGenerating AI Explanations... (this might take 5-10 seconds)")
# SHAP forces the AI to explain exactly which columns influenced its decision the most
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test)

# Draw the visual explanation
shap.summary_plot(shap_values, X_test)