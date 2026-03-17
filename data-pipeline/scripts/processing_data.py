import pandas as pd
import numpy as np

# Load the dataset
df_train = pd.read_csv(r'D:\Y4_HK2_2025_2026\CNM\final\aio2025-mlops-project01\data-pipeline\data\customer_churn_dataset-training-master.csv')

# Split the dataframe into 10 parts
splits = np.array_split(df_train, 10)

# Unpack the list into individual variables
df_p1, df_p2, df_p3, df_p4, df_p5, df_p6, df_p7, df_p8, df_p9, df_p10 = splits

# Export each split to a separate CSV file
for i, df in enumerate(splits, 1):
    df.to_csv(rf'D:\Y4_HK2_2025_2026\CNM\final\aio2025-mlops-project01\data-pipeline\data\raw\train_period_{i}.csv', index=False)


# handle missing value
df_processed = df_train.copy()
print(df_processed.isnull().sum())
# Drop rows with missing values
df_processed = df_processed.dropna()
print(df_processed.isnull().sum())

# Count how many rows are duplicates based on CustomerID
duplicate_count = df_processed.duplicated(subset=['CustomerID']).sum()
print(f"Number of duplicate CustomerIDs: {duplicate_count}")
# View the actual duplicate rows
duplicates = df_processed[df_processed.duplicated(subset=['CustomerID'], keep=False)]
print(duplicates.sort_values(by='CustomerID').head())
# Keep the first occurrence and remove subsequent ones
df_processed = df_processed.drop_duplicates(subset=['CustomerID'], keep='first')

# Convert datatype
df_processed['CustomerID'] = df_processed['CustomerID'].astype("int64")
int_columns = ['Age', 'Tenure', 'Support Calls', 'Last Interaction']
for col in int_columns:
    df_processed[col] = df_processed[col].astype(int)

# Handle categories
categorical_features = ['Gender', 'Subscription Type', 'Contract Length']
for col in categorical_features:
    print(f"{col}: {df_processed[col].unique()}")
# One-hot encoding (for tree-based models)
df_processed = pd.get_dummies(df_processed, columns=categorical_features, drop_first=True)

# Feature engineering
df_processed['Tenure_Age_Ratio'] = df_processed['Tenure'] / (df_processed['Age'] + 1)
df_processed['Spend_per_Usage'] = df_processed['Total Spend'] / (df_processed['Usage Frequency'] + 1)
df_processed['Support_Calls_per_Tenure'] = df_processed['Support Calls'] / (df_processed['Tenure'] + 1)

# Create customer segments based on spending
df_processed['Spending_Group'] = pd.qcut(df_processed['Total Spend'], q=4, labels=['Low', 'Medium', 'High', 'Very High'])

# Create tenure groups
df_processed['Tenure_Group'] = pd.cut(df_processed['Tenure'], 
                                     bins=[0, 12, 24, 36, 100], 
                                     labels=['<1yr', '1-2yr', '2-3yr', '3+yr'])

# Add categorical features to the list
categorical_features.extend(['Spending_Group', 'Tenure_Group'])

# Export
import os
out_dir = '../data/processed'
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'df_processed.csv')

df_processed.to_csv(out_path, index=False)
print(f"Exported df_processed to {out_path}")