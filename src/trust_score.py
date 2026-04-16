accuracy = 0.9999

# Explainability score
explainability = 0.6271

# Robustness score (based on attack performance)
# Use average of attack accuracies
noise_acc = 0.3811
poison_acc = 0.9496
feature_acc = 0.9327

robustness = (noise_acc + poison_acc + feature_acc) / 3

# =========================
# TRUST SCORE
# =========================

trust_score = (
    0.4 * accuracy +
    0.3 * explainability +
    0.3 * robustness
)

print("\n--- TRUST SCORE ---")
print(f"Accuracy       : {accuracy:.4f}")
print(f"Explainability : {explainability:.4f}")
print(f"Robustness     : {robustness:.4f}")
print(f"\nFINAL TRUST SCORE: {trust_score:.4f}")