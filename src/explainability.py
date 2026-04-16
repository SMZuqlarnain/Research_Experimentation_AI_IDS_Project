import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import os
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Create results directory if it doesn't exist
os.makedirs("results", exist_ok=True)

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/combined_dataset.csv", nrows=200000)

print("Original Shape:", df.shape)

# =========================
# CLEAN DATA
# =========================
df.columns = df.columns.str.strip()
df = df.loc[:, ~df.columns.duplicated()]
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

print("After Cleaning Shape:", df.shape)

# =========================
# LABEL PROCESSING
# =========================
label_col = [col for col in df.columns if 'label' in col.lower()][0]
df[label_col] = df[label_col].apply(lambda x: 0 if str(x).lower() == 'benign' else 1)

# =========================
# FEATURES & TARGET
# =========================
X = df.drop(columns=[label_col])
y = df[label_col]

X = X.select_dtypes(include=[np.number])

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# MODEL TRAINING
# =========================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model trained ")
print(f"Training accuracy: {model.score(X_train, y_train):.4f}")
print(f"Test accuracy: {model.score(X_test, y_test):.4f}")

# =========================
# SHAP EXPLAINER
# =========================
explainer = shap.TreeExplainer(model)

# Use small sample for SHAP (IMPORTANT for performance)
X_sample = X_test.iloc[:200]

# Get SHAP values
shap_values = explainer.shap_values(X_sample)

# Handle multi-output case (binary classification gives 2 classes)
if isinstance(shap_values, list) or (hasattr(shap_values, 'shape') and len(shap_values.shape) > 2):
    # For binary classification, use class 1 (attack class)
    shap_values_to_use = shap_values[:, :, 1] if len(shap_values.shape) == 3 else shap_values[1]
    expected_value = explainer.expected_value[1] if hasattr(explainer.expected_value, '__len__') else explainer.expected_value
else:
    shap_values_to_use = shap_values
    expected_value = explainer.expected_value

print(f"SHAP values shape: {shap_values_to_use.shape}")

# =========================
# GLOBAL EXPLANATION - Summary Plot
# =========================
print("Generating summary plot...")
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values_to_use, X_sample, show=False)
plt.tight_layout()
plt.savefig("results/shap_summary.png", dpi=150, bbox_inches='tight')
plt.close()
print("Summary plot saved ✓")

# =========================
# LOCAL EXPLANATION - Force Plot (Fixed for v0.20+)
# =========================
print("Generating force plot...")

# Correct syntax for SHAP v0.20+
# Method 1: Use waterfall plot (recommended for single explanation)
plt.figure(figsize=(20, 4))
shap.plots.waterfall(
    shap.Explanation(
        values=shap_values_to_use[0],
        base_values=expected_value,
        data=X_sample.iloc[0].values,
        feature_names=X_sample.columns.tolist()
    ),
    show=False
)
plt.tight_layout()
plt.savefig("results/shap_waterfall.png", dpi=150, bbox_inches='tight')
plt.close()

# Method 2: Alternative - force plot using matplotlib (if you prefer force plot)
try:
    # For SHAP >= 0.20, use this syntax
    force_plot = shap.force_plot(
        expected_value,
        shap_values_to_use[0,:],
        X_sample.iloc[0,:],
        matplotlib=True,
        show=False
    )
    plt.figure()
    shap.force_plot(
        expected_value,
        shap_values_to_use[0,:],
        X_sample.iloc[0,:],
        matplotlib=True,
        show=False
    )
    plt.savefig("results/shap_force.png", dpi=150, bbox_inches='tight', format='png')
    plt.close()
except:
    print("Force plot alternative failed, waterfall plot saved instead")

print("SHAP explanations saved in /results ")

# =========================
# LIME EXPLAINABILITY
# =========================
from lime.lime_tabular import LimeTabularExplainer

print("\nGenerating LIME explanation...")

# Convert to numpy
X_train_np = X_train.values
X_test_np = X_test.values

# Create explainer
lime_explainer = LimeTabularExplainer(
    training_data=X_train_np,
    feature_names=X.columns.tolist(),
    class_names=["Benign", "Attack"],
    mode="classification"
)

# Pick one sample
sample_index = 0
exp = lime_explainer.explain_instance(
    X_test_np[sample_index],
    model.predict_proba,
    num_features=10
)

# Save explanation as HTML
exp.save_to_file("results/lime_explanation.html")

# Optional: also save as image (matplotlib)
fig = exp.as_pyplot_figure()
fig.savefig("results/lime_plot.png", dpi=150, bbox_inches='tight')

print("LIME explanation saved in /results ✅")

# =========================
# EXPLAINABILITY SCORE (E)
# =========================

# Get feature importance from model
importances = model.feature_importances_

# Sort descending
sorted_importances = np.sort(importances)[::-1]

# Take top 10 features
top_k = 10
top_importance_sum = np.sum(sorted_importances[:top_k])

# Normalize (total importance = 1)
explainability_score = top_importance_sum

print("\n=== EXPLAINABILITY SCORE ===")
print(f"Top-{top_k} Feature Contribution: {explainability_score:.4f}")

# =========================
# ADDITIONAL: Feature Importance Bar Plot
# =========================
print("\nGenerating feature importance plot...")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False).head(20)

plt.figure(figsize=(10, 8))
plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.xlabel('Feature Importance')
plt.title('Top 20 Feature Importances')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=150, bbox_inches='tight')
plt.close()
print("Feature importance plot saved ")

print("\ All visualizations saved to 'results/' directory")