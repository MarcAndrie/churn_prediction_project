import pandas as pd

# Load the dataset directly from the web
url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(url)

# Print the shape (number of rows and columns)
print("Dataset Shape:", df.shape)

# Print the first 5 rows to see what the data looks like
print("\nFirst 5 rows:")
print(df.head())

# Print the data types of each column (this is critical for finding messy data)
print("\nData Types:")
print(df.info())

# Force the TotalCharges column to be numeric. 
# errors='coerce' tells Pandas: "If you find a blank space you can't turn into a number, just make it NaN (blank)"
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Now fill those blank NaN values with 0
df['TotalCharges'] = df['TotalCharges'].fillna(0)

# Print the info again to verify it changed from 'object' to 'float64'
print("\n--- After Cleaning ---")
print(df.info())

import matplotlib.pyplot as plt
import seaborn as sns

# Make the graphs look nice
sns.set_theme(style="whitegrid")

# --- Graph 1: The Baseline (How many people actually churn?) ---
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Churn', palette='Set2')
plt.title('Total Customers: Churn vs Retained')
plt.show() # This pauses the script and opens the graph window!

# --- Graph 2: Churn by Contract Type ---
# Hypothesis: Month-to-month contracts churn more because they aren't locked in.
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='Contract', hue='Churn', palette='Set1')
plt.title('Churn by Contract Type')
plt.show()

# --- Graph 3: Churn vs Monthly Charges ---
# Hypothesis: Do higher bills cause people to leave?
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='MonthlyCharges', hue='Churn', multiple="stack", bins=30)
plt.title('Distribution of Monthly Charges by Churn')
plt.show()

# Save the cleaned data to a new file
df.to_csv('cleaned_telco.csv', index=False)