import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv("data/combined_dataset.csv")

print("Original Shape:", df.shape)

# =========================
# 2. CLEAN DATA
# =========================

# Remove duplicate columns (common in CICIDS)
df = df.loc[:, ~df.columns.duplicated()]

# Replace infinite values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Drop rows with null values
df.dropna(inplace=True)

print("After Cleaning Shape:", df.shape)

# =========================
# 3. LABEL PROCESSING
# =========================

# Normalize column names
df.columns = df.columns.str.strip()

# Find label column (usually 'Label')
label_col = [col for col in df.columns if 'label' in col.lower()][0]

# Convert to binary
df[label_col] = df[label_col].apply(lambda x: 0 if str(x).lower() == 'benign' else 1)

# =========================
# 4. SPLIT FEATURES & TARGET
# =========================

X = df.drop(columns=[label_col])
y = df[label_col]

# Ensure numeric
X = X.select_dtypes(include=[np.number])

# =========================
# 5. TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 6. MODEL TRAINING
# =========================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# =========================
# 7. EVALUATION
# =========================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n=== RESULTS ===")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")