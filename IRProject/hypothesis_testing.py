"""Hypothesis (Semantic Gap Reduction): 
LSA (A1) is better than basic VSM (A2) with respect to Mean Average Precision (MAP) (E) in document retrieval (T) on 
the Cranfield dataset (D) under the assumption that documents with similar topics may not share exact keywords (A)."""

# Import necessary libraries
import numpy as np
from scipy import stats

def paired_t_test(A1_Metric_vals, A2_Metric_vals, alpha=0.05):

    """
    Perform hypothesis testing to compare the performance of two methods (LSA and VSM) based on metric values (MAP scores).
    """
    
    # Calculate the mean and standard deviation of both methods
    a1_mean = np.mean(A1_Metric_vals)
    a2_mean = np.mean(A2_Metric_vals)
    a1_std = np.std(A1_Metric_vals)
    a2_std = np.std(A2_Metric_vals)

    # Perform a t-test to compare the means of the two groups
    t_statistic, p_value = stats.ttest_rel(A1_Metric_vals, A2_Metric_vals)

    # Print the results
    print(f"A1 Mean : {a1_mean:.3f}, Standard Deviation: {a1_std:.3f}")
    print(f"A2 Mean : {a2_mean:.3f}, Standard Deviation: {a2_std:.3f}")
    print(f"T-statistic: {t_statistic:.3f}, P-value: {p_value:.3f}")

    # Check if the null hypothesis can be rejected
    alpha = 0.05
    if p_value < alpha:
        print("Reject the null hypothesis: A1 performs no better than or equal to A2.")
    else:
        print("Fail to reject the null hypothesis: A1 performs better than A2.")