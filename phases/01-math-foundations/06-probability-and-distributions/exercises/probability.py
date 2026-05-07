import math
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


def sample_exponential(lam, n=10000):
    samples = []
    for _ in range(n):
        u = random.random()
        # Inverse CDF formula
        x = -math.log(1 - u) / lam
        samples.append(x)
    return samples


# Manual Calculation
def manual_cross_entropy(logits, target):
    max_l = max(logits)
    log_sum_exp = max_l + math.log(sum(math.exp(z - max_l) for z in logits))
    log_probs = [z - log_sum_exp for z in logits]
    return -log_probs[target]


def analyze_sequence(log_probs):
    # Total log prob (sum because they are logs)
    total_log_p = sum(log_probs)

    # Raw probability (might be 0.0 if sequence is long, hence why we use logs!)
    try:
        raw_p = math.exp(total_log_p)
    except OverflowError:
        raw_p = 0.0

    return total_log_p, raw_p


def main():
    # Verification
    lam = 1.5
    samples = sample_exponential(lam)

    plt.hist(samples, bins=100, density=True, alpha=0.6, label="Samples")
    # Plot true PDF: f(x) = lambda * exp(-lambda * x)
    x_vals = [i / 100 for i in range(500)]
    y_vals = [lam * math.exp(-lam * x) for x in x_vals]
    plt.plot(x_vals, y_vals, "r", label="True PDF")
    plt.legend()
    plt.show()

    # Define probabilities for a die loaded toward 6
    p_die = [0.1, 0.1, 0.1, 0.1, 0.1, 0.5]

    # 1. Build Joint Distribution Table (Assuming independence for the construction)
    joint_table = np.outer(p_die, p_die)

    # 2. Compute Marginals
    marginal_x = np.sum(joint_table, axis=1)
    marginal_y = np.sum(joint_table, axis=0)

    # 3. Check Independence: Does P(X,Y) == P(X) * P(Y)?
    is_independent = np.allclose(joint_table, np.outer(marginal_x, marginal_y))

    print(f"Marginal X: {marginal_x}")
    print(f"Independent? {is_independent}")

    logits = [2.0, 0.5, -1.0, 3.0, 0.1]
    target = 3

    loss_val = manual_cross_entropy(logits, target)

    # PyTorch Verification
    pt_logits = torch.tensor([logits])
    pt_target = torch.tensor([target])
    criterion = nn.CrossEntropyLoss()
    pt_loss = criterion(pt_logits, pt_target)

    print(f"Manual Loss: {loss_val:.4f}")
    print(f"PyTorch Loss: {pt_loss.item():.4f}")

    # Test with 50 words, each with p=0.01
    word_p = 0.01
    word_log_p = math.log(word_p)
    sentence_logs = [word_log_p] * 50

    total_log, raw = analyze_sequence(sentence_logs)
    print(f"Total Log Probability: {total_log:.4f}")
    print(f"Equivalent Raw Probability: {raw}")  # Will be extremely small!


if __name__ == "__main__":
    main()
