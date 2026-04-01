# Copyright (C) 2025 - 2026 ETH Zurich, Carl Schiebroek

from sklearn.ensemble import RandomForestRegressor
from src.stats_stuff import get_stats


def train_RFR(X_train, y_train, X_test, y_test,smiles_lao,smiles_train,max_depth=None,n_estimators=300,model_seed=42):
    """
    Train a Random Forest regression model and evaluate on both test and training sets.
    This function trains a Random Forest model on the provided training data,
    makes predictions on both the test and training sets, and calculates
    performance statistics.
    Parameters
    ----------
    X_train : array-like
        Feature matrix for training the model
    y_train : array-like
        Target values for training the model
    X_test : array-like
        Feature matrix for testing the model
    y_test : array-like
        Target values for testing the model
    smiles_lao : list
        SMILES strings for the leave-assay-out test set
    smiles_train : list
        SMILES strings for the training set
    max_depth : int or None, optional
        Maximum depth of the trees in the forest. If None, nodes are expanded
        until all leaves are pure. Default is None.
    n_estimators : int, optional
        Number of trees in the forest. Default is 300.
    Returns
    -------
    tuple
        A tuple containing three elements:
        - results (dict): Dictionary with predictions, actual values, and SMILES for 
          both test and training sets
        - stats_results (dict): Dictionary with performance statistics for both sets
        - model (RandomForestRegressor): The trained model
    """
    model = RandomForestRegressor(max_depth=max_depth, random_state=model_seed,max_features = 'sqrt',n_estimators=n_estimators)
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)
    y_pred_train = model.predict(X_train)
    

    results = {
        "test_set_leave_assay_out": (y_pred_test, y_test, smiles_lao),
        "train_set": (y_pred_train, y_train, smiles_train),
    }
    stats_results = {}
    for key in results.keys():
        stats_results[key] = get_stats(results[key][1], results[key][0])
    return results, stats_results,model
