import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/combined_dataset.csv", nrows=200000)

df.columns = df.columns.str.strip()
df = df.loc[:, ~df.columns.duplicated()]
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# =========================
# LABEL PROCESSING
# =========================
label_col = [col for col in df.columns if 'label' in col.lower()][0]
df[label_col] = df[label_col].apply(lambda x: 0 if str(x).lower() == 'benign' else 1)

X = df.drop(columns=[label_col])
y = df[label_col]

X = X.select_dtypes(include=[np.number])

# =========================
# SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# BASELINE MODEL
# =========================
model = RandomForestClassifier(n_estimators=100, n_jobs=-1)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

baseline_acc = accuracy_score(y_test, y_pred)
baseline_f1 = f1_score(y_test, y_pred)

print("\n=== BASELINE ===")
print(f"Accuracy: {baseline_acc:.4f}")
print(f"F1 Score: {baseline_f1:.4f}")

# =========================
# 1. NOISE ATTACK (STRONG)
# =========================
X_test_noisy = X_test.copy()

noise = np.random.normal(0, 1, X_test_noisy.shape) * X_test_noisy.std().values
X_test_noisy += noise

# ✅ FIXED CLIP
X_test_noisy = X_test_noisy.clip(lower=X_test.min(), upper=X_test.max(), axis=1)

y_pred_noise = model.predict(X_test_noisy)

noise_acc = accuracy_score(y_test, y_pred_noise)
noise_f1 = f1_score(y_test, y_pred_noise)

print("\n=== NOISE ATTACK (STRONG) ===")
print(f"Accuracy: {noise_acc:.4f}")
print(f"F1 Score: {noise_f1:.4f}")

# =========================
# 2. LABEL POISONING (20%)
# =========================
y_train_poisoned = y_train.copy()

num_flip = int(0.2 * len(y_train_poisoned))
flip_indices = np.random.choice(y_train_poisoned.index, num_flip, replace=False)

y_train_poisoned.loc[flip_indices] = 1 - y_train_poisoned.loc[flip_indices]

model_poisoned = RandomForestClassifier(n_estimators=100, n_jobs=-1)
model_poisoned.fit(X_train, y_train_poisoned)

y_pred_poison = model_poisoned.predict(X_test)

poison_acc = accuracy_score(y_test, y_pred_poison)
poison_f1 = f1_score(y_test, y_pred_poison)

print("\n=== LABEL POISONING ATTACK (20%) ===")
print(f"Accuracy: {poison_acc:.4f}")
print(f"F1 Score: {poison_f1:.4f}")

# =========================
# 3. FEATURE POISONING (15%)
# =========================
X_test_feature_poison = X_test.copy()

feature_noise = np.random.normal(0, 0.5, X_test_feature_poison.shape) * X_test_feature_poison.std().values
X_test_feature_poison += feature_noise

# ✅ FIXED CLIP
X_test_feature_poison = X_test_feature_poison.clip(
    lower=X_test.min(),
    upper=X_test.max(),
    axis=1
)

y_pred_feature = model.predict(X_test_feature_poison)

feature_acc = accuracy_score(y_test, y_pred_feature)
feature_f1 = f1_score(y_test, y_pred_feature)

print("\n=== FEATURE POISONING ATTACK (15% noise) ===")
print(f"Accuracy: {feature_acc:.4f}")
print(f"F1 Score: {feature_f1:.4f}")

# =========================
# SUMMARY
# =========================
print("\n" + "="*50)
print("=== ROBUSTNESS TEST SUMMARY ===")
print("="*50)

print(f"Baseline Accuracy        : {baseline_acc:.4f}")
print(f"Baseline F1 Score        : {baseline_f1:.4f}")
print("-"*50)

print(f"Noise Attack Accuracy    : {noise_acc:.4f} (Δ = {baseline_acc - noise_acc:.4f})")
print(f"Noise Attack F1 Score    : {noise_f1:.4f} (Δ = {baseline_f1 - noise_f1:.4f})")
print("-"*50)

print(f"Label Poison Accuracy    : {poison_acc:.4f} (Δ = {baseline_acc - poison_acc:.4f})")
print(f"Label Poison F1 Score    : {poison_f1:.4f} (Δ = {baseline_f1 - poison_f1:.4f})")
print("-"*50)

print(f"Feature Poison Accuracy  : {feature_acc:.4f} (Δ = {baseline_acc - feature_acc:.4f})")
print(f"Feature Poison F1 Score  : {feature_f1:.4f} (Δ = {baseline_f1 - feature_f1:.4f})")

print("="*50)

# =========================
# ROBUSTNESS INTERPRETATION
# =========================
print("\n=== ROBUSTNESS ASSESSMENT ===")

if noise_acc < 0.7:
    print(" LOW ROBUSTNESS: Model is vulnerable to adversarial attacks")
    print("   Recommendations:")
    print("   - Add noise during training (data augmentation)")
    print("   - Apply adversarial training")
elif noise_acc < 0.9:
    print(" MODERATE ROBUSTNESS: Some vulnerability detected")
else:
    print(" HIGH ROBUSTNESS: Model is stable under attacks")