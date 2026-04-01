# Copyright (C) 2025 - 2026 ETH Zurich, Carl Schiebroek

import numpy as np
from scipy import stats
import seaborn as sns

def extract_credible_intervals(data, credibility=95):
    """
    Extract credible intervals from a distribution of data.

    This function calculates the Bayesian credible interval for a given dataset
    along with the median value. It uses a binomial distribution to determine
    the appropriate interval that contains the specified credibility level.

    Parameters
    ----------
    data : array-like
        The input data array from which to calculate credible intervals.
    credibility : float, optional
        The credibility level in percentage (default is 95), representing the 
        probability that the true value lies within the returned interval.

    Returns
    -------
    tuple or None
        A tuple containing (lower_bound, upper_bound, median) of the credible interval.
        Returns None if there is not enough data to calculate the interval at the 
        specified credibility level.

    Notes
    -----
    The function sorts the input data and uses a binomial distribution with p=0.5
    to determine the appropriate indices for the credible interval boundaries.
    """
    data = np.sort(data)
    median = np.median(data)
    N = data.size
    Nmax = N // 2
    firstel = np.arange(Nmax)
    lastel = np.array([N - 1 - k for k in firstel])

    bd = stats.binom(N, 0.5)
    pmf_values = [2 * bd.pmf(k) for k in firstel]
    cumulative = np.cumsum(pmf_values)
    credibility_vals = [np.maximum(1 - x, 0.0) for x in cumulative]

    for k in reversed(range(Nmax)):
        if credibility_vals[k] >= credibility / 100:
            return (data[firstel[k]], data[lastel[k]], median)
    return (None, None, None)

from scipy.stats import friedmanchisquare
from scikit_posthocs import posthoc_conover_friedman
def get_stat_diff(metric_list, names_list):
    _, p_value = friedmanchisquare(*metric_list)
    if p_value > 0.05:
        print("No significant difference between groups.")
    array_data = np.array(metric_list)
    posthoc_results = posthoc_conover_friedman(array_data.T, p_adjust='bonferroni')
    posthoc_results.index = names_list
    posthoc_results.columns = names_list
    return posthoc_results

def get_best_method(metric_name, metric_list, experiment_names):
    min_median = float('inf') if metric_name == 'medianae' else float('-inf')
    min_combination = None
    min_combination_idx = None
    for i,(metric_vals, experiment_name) in enumerate(zip(metric_list, experiment_names)):
        median = np.median(metric_vals)
        if (metric_name == 'medianae' and median < min_median) or (metric_name == 'kendall' and median > min_median):
            min_median = median
            min_combination = experiment_name
            min_combination_idx = i
    if min_combination is None:
        print("No valid combination found.")
    else:
        print(f"Combination with lowest {metric_name}: {min_combination} with median {min_median}, index {min_combination_idx}")
    return min_combination, min_median, min_combination_idx

def get_significantly_different(posthoc_results, min_combination_idx, experiment_names,alpha=0.05):
    results = posthoc_results.iloc[min_combination_idx,:]
    colors = sns.color_palette("colorblind", 4)
    color_names = colors.as_hex()
    exp_to_color = {}
    for i, experiment_name in enumerate(experiment_names):
        if i == min_combination_idx:
            exp_to_color[experiment_name] = color_names[0]  # best method color
        else:
            p_value = results[i]
            if p_value < alpha:
                exp_to_color[experiment_name] = color_names[2]  # significantly different color
            else:
                exp_to_color[experiment_name] = color_names[1]  # not significantly different color
    return exp_to_color