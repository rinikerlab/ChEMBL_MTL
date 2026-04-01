# Copyright (C) 2025 - 2026 ETH Zurich, Carl Schiebroek

from sklearn import metrics
from scipy import stats

def get_stats(test, preds):
    """
    Calculate various statistical metrics comparing test values with predictions.
    
    Parameters
    ----------
    test : array-like
        The ground truth (correct) target values.
    preds : array-like
        The estimated target values (predictions).
        
    Returns
    -------
    dict
        Dictionary containing the following metrics:
        - median_absolute_error: Median absolute error regression loss
        - mean_absolute_error: Mean absolute error regression loss
        - root_mean_squared_error: Root mean squared error regression loss
        - r2_score: Coefficient of determination (R^2)
        - pearsonr: Pearson correlation coefficient
        - kendalltau: Kendall's tau correlation coefficient
        - spearmanr: Spearman rank correlation coefficient
        - fraction_within_03: Fraction of predictions within 0.3 units of true value
        - fraction_within_1: Fraction of predictions within 1 unit of true value
    """
    return {
        "median_absolute_error": metrics.median_absolute_error(test, preds),
        "mean_absolute_error": metrics.mean_absolute_error(test, preds),
        "root_mean_squared_error": metrics.root_mean_squared_error(test, preds),
        "r2_score": metrics.r2_score(test, preds),
        "pearsonr": stats.pearsonr(test, preds)[0],
        "kendalltau": stats.kendalltau(test, preds)[0],
        "spearmanr": stats.spearmanr(test, preds)[0],
        "fraction_within_03": len([1 for i in range(len(test)) if abs(test[i] - preds[i]) < 0.3]) / len(test),
        "fraction_within_1": len([1 for i in range(len(test)) if abs(test[i] - preds[i]) < 1]) / len(test),
    }