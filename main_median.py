import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import itertools

# Set random seed for any potential random operations, though our test is exact
np.random.seed(42)

def main() -> None:
    """
    Executes an exact permutation test and visualizes the results.
    
    This calculates the difference in medians between a treatment and 
    control group for every possible unique permutation of the combined data 
    (an exact test, rather than a random sampling test like in main.py).
    """
    # 1. Define our two groups of data based on the question
    treatment: np.ndarray = np.array([2, 3, 6, 1])
    control: np.ndarray = np.array([0, 3, 2, 7])
    
    # Calculate the observed difference in medians (Treatment minus Control)
    observed_diff: float = float(np.median(treatment) - np.median(control))
    print(f"Observed difference (Treatment - Control): {observed_diff}")
    
    # 2. Combine all data into a single array for permutation
    combined: np.ndarray = np.concatenate([treatment, control])
    n_treatment: int = len(treatment)
    
    # Create a list of all indices (0 to 7) to help us find all combinations
    indices: list[int] = list(range(len(combined)))
    
    # 3. Calculate exact permutation differences
    # We use itertools.combinations to find all unique ways to pick 4 items out of 8.
    # This prevents randomness and gives us the "exact" distribution of all possibilities.
    perm_diffs: list[float] = []
    
    # itertools.combinations will yield 70 unique tuples of indices out of 8 possible indices
    for treatment_indices in itertools.combinations(indices, n_treatment):
        # The control group gets all the remaining indices not picked for treatment
        control_indices: list[int] = [i for i in indices if i not in treatment_indices]
        
        # Create the new permuted groups based on these exactly assigned indices
        perm_treatment: np.ndarray = combined[list(treatment_indices)]
        perm_control: np.ndarray = combined[control_indices]
        
        # Calculate the difference in medians for this specific permutation
        diff: float = float(np.median(perm_treatment) - np.median(perm_control))
        perm_diffs.append(diff)
    
    # Convert list to a NumPy array for easier mathematical operations
    perm_diffs_array: np.ndarray = np.array(perm_diffs)
    
    # 4. Calculate the precise p-value
    # The hypothesis asks for "difference in medians >= 0". 
    # Therefore, we find the proportion of permuted differences that are
    # greater than or equal to zero (which matches our observed difference of 0.0).
    p_value_greater_equal: float = np.sum(perm_diffs_array >= observed_diff) / len(perm_diffs_array)
    p_value_less_equal: float = np.sum(perm_diffs_array <= observed_diff) / len(perm_diffs_array)
    
    print(f"Exact permutation p-value (>= observed): {p_value_greater_equal:.3f}")
    print(f"Exact permutation p-value (<= observed): {p_value_less_equal:.3f}")
    
    # The final answer the platform is looking for:
    print(f"\n---> Final Answer for platform (rounded to 3 decimal digits): {p_value_greater_equal:.3f} <---")

    # 5. Plot the distribution of permuted differences
    plt.figure(figsize=(10, 6))
    sns.histplot(perm_diffs_array, kde=True, color='lightblue', edgecolor='black', bins=10)
    
    # Draw a line where our observed difference falls on the distribution
    plt.axvline(
        x=observed_diff, 
        color='red', 
        linestyle='dashed', 
        linewidth=2, 
        label=f'Observed difference ({observed_diff})'
    )
    
    plt.title('Exact Permutation Test: Distribution of Permuted Differences')
    plt.xlabel('Difference in Medians (Treatment - Control)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
