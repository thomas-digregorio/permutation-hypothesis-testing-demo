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
    
    This calculates the difference in means between a treatment and 
    control group for every possible unique permutation of the combined data 
    (an exact test).
    """
    # 1. Define our two groups of data based on the question
    control: np.ndarray = np.array([1, 3, 5])
    treatment: np.ndarray = np.array([2, 4, 6])
    
    # Calculate the observed difference in means (Treatment minus Control)
    observed_diff: float = float(np.mean(treatment) - np.mean(control))
    print(f"Observed difference (Treatment - Control): {observed_diff}")
    
    # 2. Combine all data into a single array for permutation
    combined: np.ndarray = np.concatenate([treatment, control])
    n_treatment: int = len(treatment)
    
    # Create a list of all indices (0 to 5) to help us find all combinations
    indices: list[int] = list(range(len(combined)))
    
    # 3. Calculate exact permutation differences
    # We use itertools.combinations to find all unique ways to pick 3 items out of 6.
    # This prevents randomness and gives us the "exact" distribution of all possibilities.
    perm_diffs: list[float] = []
    
    # itertools.combinations will yield 20 unique tuples of indices out of 6 possible indices
    for treatment_indices in itertools.combinations(indices, n_treatment):
        # The control group gets all the remaining indices not picked for treatment
        control_indices: list[int] = [i for i in indices if i not in treatment_indices]
        
        # Create the new permuted groups based on these exactly assigned indices
        perm_treatment: np.ndarray = combined[list(treatment_indices)]
        perm_control: np.ndarray = combined[control_indices]
        
        # Calculate the difference in means for this specific permutation
        diff: float = float(np.mean(perm_treatment) - np.mean(perm_control))
        perm_diffs.append(diff)
    
    # Convert list to a NumPy array for easier mathematical operations
    perm_diffs_array: np.ndarray = np.array(perm_diffs)
    
    # 4. Calculate the answer to the specific question
    # "How many of the (6 choose 3) = 20 possible random permutations ... have a difference >= the observed?"
    # We use np.isclose or direct comparison. Since the values are integers and their means are well-behaved fractions (x/3), 
    # we might want to round slightly just in case of floating point errors, or use >= directly.
    # To be perfectly safe with floats, we can check if it's greater than or very close to observed_diff.
    # A simple threshold is fine here.
    count_greater_equal: int = int(np.sum(perm_diffs_array >= observed_diff - 1e-9))
    
    print(f"Total permutations: {len(perm_diffs_array)}")
    print(f"Number of permutations with difference >= observed: {count_greater_equal}")
    
    # The final answer the platform is looking for:
    print(f"\n---> Final Answer for platform (integer count): {count_greater_equal} <---")

    # 5. Plot the distribution of permuted differences
    plt.figure(figsize=(10, 6))
    
    # Using specific bins to capture discrete nature of the differences
    sns.histplot(perm_diffs_array, kde=True, color='lightblue', edgecolor='black', bins=10)
    
    # Draw a line where our observed difference falls on the distribution
    plt.axvline(
        x=observed_diff, 
        color='red', 
        linestyle='dashed', 
        linewidth=2, 
        label=f'Observed difference ({observed_diff:.2f})'
    )
    
    plt.title('Exact Permutation Test: Distribution of Permuted Differences in Means')
    plt.xlabel('Difference in Means (Treatment - Control)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
