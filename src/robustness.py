import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", nrows=200000)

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
model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

baseline_acc = accuracy_score(y_test, y_pred)
baseline_f1 = f1_score(y_test, y_pred)

print("\n=== BASELINE ===")
print(f"Accuracy: {baseline_acc:.4f}")
print(f"F1 Score: {baseline_f1:.4f}")

# =========================
# 1. NOISE ATTACK (FIXED)
# =========================
X_test_noisy = X_test.copy()

# Convert to numpy array for proper broadcasting
X_test_numpy = X_test_noisy.values

# Generate noise with correct shape (samples, features)
noise_std = X_test_noisy.std().values  # Get standard deviation as array
noise = np.random.normal(0, 1, X_test_numpy.shape) * noise_std

# Add noise
X_test_noisy_numpy = X_test_numpy + noise

# Clip to realistic range
X_test_noisy_numpy = np.clip(X_test_noisy_numpy, X_test.min().values, X_test.max().values)

# Convert back to DataFrame
X_test_noisy = pd.DataFrame(X_test_noisy_numpy, columns=X_test.columns, index=X_test.index)

y_pred_noise = model.predict(X_test_noisy)

noise_acc = accuracy_score(y_test, y_pred_noise)
noise_f1 = f1_score(y_test, y_pred_noise)

print("\n=== NOISE ATTACK (STRONG) ===")
print(f"Accuracy: {noise_acc:.4f}")
print(f"F1 Score: {noise_f1:.4f}")

# =========================
# 2. LABEL POISONING (STRONGER)
# =========================
y_train_poisoned = y_train.copy()

# Increase poisoning to 20%
num_flip = int(0.2 * len(y_train_poisoned))
flip_indices = np.random.choice(y_train_poisoned.index, num_flip, replace=False)

y_train_poisoned.loc[flip_indices] = 1 - y_train_poisoned.loc[flip_indices]

# Retrain model
model_poisoned = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
model_poisoned.fit(X_train, y_train_poisoned)

y_pred_poison = model_poisoned.predict(X_test)

poison_acc = accuracy_score(y_test, y_pred_poison)
poison_f1 = f1_score(y_test, y_pred_poison)

print("\n=== LABEL POISONING ATTACK (20%) ===")
print(f"Accuracy: {poison_acc:.4f}")
print(f"F1 Score: {poison_f1:.4f}")

# =========================
# 3. FEATURE POISONING (ADDITIONAL TEST)
# =========================
X_train_poisoned = X_train.copy()

# Corrupt 15% of training features
feature_noise = np.random.normal(0, X_train_poisoned.std().values * 2, X_train_poisoned.shape)
X_train_poisoned_numpy = X_train_poisoned.values + feature_noise
X_train_poisoned = pd.DataFrame(X_train_poisoned_numpy, columns=X_train.columns, index=X_train.index)

# Retrain model on poisoned features
model_feature_poisoned = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
model_feature_poisoned.fit(X_train_poisoned, y_train)

y_pred_feature = model_feature_poisoned.predict(X_test)
feature_poison_acc = accuracy_score(y_test, y_pred_feature)
feature_poison_f1 = f1_score(y_test, y_pred_feature)

print("\n=== FEATURE POISONING ATTACK (15% noise) ===")
print(f"Accuracy: {feature_poison_acc:.4f}")
print(f"F1 Score: {feature_poison_f1:.4f}")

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
print(f"Feature Poison Accuracy  : {feature_poison_acc:.4f} (Δ = {baseline_acc - feature_poison_acc:.4f})")
print(f"Feature Poison F1 Score  : {feature_poison_f1:.4f} (Δ = {baseline_f1 - feature_poison_f1:.4f})")
print("="*50)

# =========================
# ROBUSTNESS ASSESSMENT
# =========================
print("\n=== ROBUSTNESS ASSESSMENT ===")
noise_drop = baseline_acc - noise_acc
poison_drop = baseline_acc - poison_acc
feature_drop = baseline_acc - feature_poison_acc

if noise_drop < 0.05 and poison_drop < 0.05 and feature_drop < 0.05:
    print(" HIGH ROBUSTNESS: Model is very resilient to attacks")
elif noise_drop < 0.10 and poison_drop < 0.10 and feature_drop < 0.10:
    print(" MEDIUM ROBUSTNESS: Model shows some resilience but could be improved")
else:
    print(" LOW ROBUSTNESS: Model is vulnerable to adversarial attacks")
    print("   Recommendations:")
    if noise_drop >= 0.10:
        print("   - Add data augmentation with noise during training")
    if poison_drop >= 0.10:
        print("   - Implement outlier detection for training labels")
    if feature_drop >= 0.10:
        print("   - Use robust scaling and feature validation")