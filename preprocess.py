import pandas as pd

# 1. Load the cleaned data from Phase 1
df = pd.read_csv('cleaned_telco.csv')

# 2. Drop columns that have no mathematical value
# A Customer ID is just a random string of letters/numbers. It doesn't cause churn!
df = df.drop(columns=['customerID'])

# 3. One-Hot Encoding
# pd.get_dummies automatically finds all text columns and converts them to binary 0/1 columns.
# drop_first=True is a statistical trick to prevent redundant data.
df_encoded = pd.get_dummies(df, drop_first=True)

# Let's see how our data changed!
print("Original Columns:", df.shape[1])
print("Encoded Columns:", df_encoded.shape[1])

# Save this ML-ready data for Phase 3
df_encoded.to_csv('ml_ready_telco.csv', index=False)
print("\nSuccess! Data is now mathematically ready for Machine Learning.")

from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# 4. Scaling
# We squeeze the big numbers down to a small scale so they don't overpower the algorithm
scaler = StandardScaler()
cols_to_scale = ['tenure', 'MonthlyCharges', 'TotalCharges']
df_encoded[cols_to_scale] = scaler.fit_transform(df_encoded[cols_to_scale])

# 5. Separate the Features (X) from the Target (y)
# X is all the data used to predict. y is the "answer" (Did they churn? 1 or 0)
X = df_encoded.drop(columns=['Churn_Yes'])
y = df_encoded['Churn_Yes']

# 6. SMOTE (Handling Imbalance)
print("\n--- Before SMOTE ---")
print("Total No Churn:", (y == 0).sum())
print("Total Churn:", (y == 1).sum())

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

print("\n--- After SMOTE ---")
print("Total No Churn:", (y_resampled == 0).sum())
print("Total Churn:", (y_resampled == 1).sum())

# Save the final X and y so we can use them in Phase 3
X_resampled.to_csv('X_train_ready.csv', index=False)
y_resampled.to_csv('y_train_ready.csv', index=False)

import joblib
joblib.dump(scaler, 'my_scaler.pkl')
print("Scaler saved!")
