import numpy as np
from sklearn.metrics import f1_score

# Simulate logits and gold labels for 1000 items and 100 classes
np.random.seed(42)
N, C = 1000, 100
gold = (np.random.rand(N, C) < 0.04).astype(np.uint8)

# Synthetic probabilities correlated with gold
probs = np.clip(gold * 0.6 + np.random.normal(0.15, 0.1, size=(N, C)), 0.0, 1.0)

# 1. Default threshold 0.5
pred_05 = (probs >= 0.5).astype(np.uint8)
macro_05 = f1_score(gold, pred_05, average="macro", zero_division=0)
print(f"Default tau=0.5 Macro-F1: {macro_05:.4f}")

# 2. Global threshold search
best_tau, best_macro = 0.5, macro_05
for tau in np.arange(0.15, 0.55, 0.02):
    p = (probs >= tau).astype(np.uint8)
    # Ensure at least 1 prediction
    for i in range(N):
        if p[i].sum() == 0:
            p[i, np.argmax(probs[i])] = 1
    m = f1_score(gold, p, average="macro", zero_division=0)
    if m > best_macro:
        best_macro = m
        best_tau = tau

print(f"Calibrated global tau={best_tau:.2f} Macro-F1: {best_macro:.4f} (+{(best_macro - macro_05):.4f})")
