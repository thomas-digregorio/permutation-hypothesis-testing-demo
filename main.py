import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

np.random.seed(42)

group1 = np.array([2, 3, 6, 1])
group2 = np.array([0, 3, 2, 7])

# observed difference
observed_diff = np.median(group2) - np.median(group1)
print(f"Observed difference: {observed_diff}")

combined = np.concatenate([group1, group2])
n1 = len(group1)
n = len(combined)

n_perm = 10000
perm_diffs = np.zeros(n_perm)

for i in range(n_perm):
    # Randomly permute the combined data
    perm = np.random.permutation(combined)
    # Split into two groups of original sizes
    perm_group1 = perm[:n1]
    perm_group2 = perm[n1:]
    # Calculate and store the difference in medians
    perm_diffs[i] = np.median(perm_group2) - np.median(perm_group1)

# p-value
p_value = np.median(np.abs(perm_diffs) >= np.abs(observed_diff))
print(f"Permutation test p-value: {p_value}")

# plot the permuted differences with observed difference
plt.figure(figsize=(10, 6))
sns.histplot(perm_diffs, kde=True, color='lightblue', edgecolor='black')
plt.axvline(x=observed_diff, color='red', linestyle='dashed', linewidth=2, label='Observed difference')
plt.axvline(x=-observed_diff, color='red', linestyle='dashed', linewidth=2)
plt.title('Permutation Test: Distribution of Permuted Differences')
plt.xlabel('Difference in Medians')
plt.ylabel('Density')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

