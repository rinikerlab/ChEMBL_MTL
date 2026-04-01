# Copyright (C) 2025 - 2026 ETH Zurich, Carl Schiebroek

import os
import logging
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem import PandasTools
from rdkit.rdBase import BlockLogs
from serenityff.charge.gnn.utils import get_graph_from_mol
import torch
import numpy as np
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina
from rdkit.Chem import rdFingerprintGenerator

# Constants
ALLOWED_DIFF_VALUES = [3, 6, 9]
ALLOWED_ELEMENTS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "H"]
LARGE_DISTANCE = 1e5


def add_standardized_smiles(df):
    """
    Generate standardized SMILES for molecules.
    
    Parameters:
    - df (pd.DataFrame): Input DataFrame.
    
    Returns:
    - pd.DataFrame: DataFrame with standardized SMILES added.
    """
    block = BlockLogs()
    try:
        canonical_smiles = df['canonical_smiles'].tolist()
        mols = [Chem.MolFromSmiles(smi) for smi in canonical_smiles]
        chargeparents = [rdMolStandardize.ChargeParent(mol) for mol in mols]
        _ = [Chem.RemoveStereochemistry(mol) for mol in chargeparents] #both the GNN and the RFs do not know about stereochemistry
        standardized_smiles = [Chem.MolToSmiles(mol) for mol in chargeparents]
        df['standardized_smiles'] = standardized_smiles
    except Exception as e:
        logging.error(f"Error in add_standardized_smiles: {e}")
    finally:
        del block
        logging.info("Standardized SMILES added successfully.")
    return df

def add_inchikeys(df):
    """
    Generate InChIKeys for molecules.
    
    Parameters:
    - df (pd.DataFrame): Input DataFrame.
    
    Returns:
    - pd.DataFrame: DataFrame with InChIKeys added.
    """
    block = BlockLogs()
    try:
        standardized_smiles = df['standardized_smiles'].tolist()
        mols = [Chem.MolFromSmiles(smi) for smi in standardized_smiles]
        inchikeys = [Chem.MolToInchiKey(mol) for mol in mols]
        df['inchikey'] = inchikeys
    except Exception as e:
        logging.error(f"Error in add_inchikeys: {e}")
    finally:
        del block
        logging.info("InChIKeys added successfully.")
    return df

def drop_duplicates(df, aggr_level):
    """
    Drop duplicates based on aggregation level.
    
    Parameters:
    - df (pd.DataFrame): Input DataFrame.
    - aggr_level (str): Aggregation level ('target' or 'assay_conditions').
    
    Returns:
    - pd.DataFrame: DataFrame with duplicates dropped.
    """
    df['assay_chembl_id_no'] = df['assay_chembl_id'].str.extract('(\d+)').astype(int)
    df = df.sort_values(by='assay_chembl_id_no', ascending=True)
    if aggr_level == 'target':
        df = df.drop_duplicates(subset=['inchikey'], keep="first")
    elif aggr_level == 'assay_conditions':
        df = df.drop_duplicates(subset=['inchikey', 'assay_conditions_hash'], keep="first")
    else:
        raise ValueError('aggr_level must be either "target" or "assay_conditions"')
    return df

def drop_unit_errors(df):
    """
    Drop rows with unit errors.
    
    Parameters:
    - df (pd.DataFrame): Input DataFrame.
    
    Returns:
    - pd.DataFrame: DataFrame with unit errors dropped.
    """
    inchi_key_dropped = []
    grouped = df.groupby(['tid', 'inchikey'])
    for name, group in grouped:
        if len(group['assay_chembl_id'].unique()) > 1:
            for index, row in group.iterrows():
                inchikey = row['inchikey']
                assay_val = row['pchembl_value']
                vals_other_assays = group['pchembl_value'].values
                if any(abs(assay_val - val_other_assay) in ALLOWED_DIFF_VALUES for val_other_assay in vals_other_assays):
                    inchi_key_dropped.append(inchikey)
    if inchi_key_dropped:
        inchi_key_dropped = list(set(inchi_key_dropped))
        df = df[~df['inchikey'].isin(inchi_key_dropped)]
        logging.info(f'Number of unit errors dropped: {len(inchi_key_dropped)}')
    return df

def keep_highest_value_per_assay(df):
    """
    Keep the highest value per assay.
    
    Parameters:
    - df (pd.DataFrame): Input DataFrame.
    
    Returns:
    - pd.DataFrame: DataFrame with highest values kept.
    """
    df = df.sort_values(by='pchembl_value', ascending=False)
    df = df.drop_duplicates(subset=['inchikey', 'assay_chembl_id'], keep="first")
    return df

def load_data(data_type, target, verbose=True):
    """
    Load data for the specified type and target.
    
    Parameters:
    - data_type (str): Type of data ('Ki' or 'IC50').
    - target (str): Target identifier.
    - verbose (bool): Verbosity flag.
    
    Returns:
    - Tuple[pd.DataFrame, pd.DataFrame]: DataFrames for target and assay conditions levels.
    """
    logging.getLogger().setLevel(logging.INFO if verbose else logging.WARNING)
    
    if data_type not in ['Ki', 'IC50']:
        raise ValueError('data_type must be either "Ki" or "IC50"')
    
    if not os.path.exists('data/csvs'):
        os.makedirs('data/csvs')

    if os.path.exists(f'data/csvs/{data_type}_full_curated_assay_conditions_level_{target}_ChEMBL34.csv'):
        df_target = pd.read_csv(f'data/csvs/{data_type}_full_curated_target_level_{target}_ChEMBL34.csv')
        df_ach = pd.read_csv(f'data/csvs/{data_type}_full_curated_assay_conditions_level_{target}_ChEMBL34.csv')
        return df_target, df_ach
    else:
        dfs = {}
        for aggr_level in ['target', 'assay_conditions']:
            logging.info(f'Loading data for {aggr_level} level')
            df_base = pd.read_csv(f'data/csvs/{data_type}_full_curated_{aggr_level}_level_ChEMBL34.csv')
            df_base = df_base[df_base['target_chembl_id'] == target]
            df_base = add_standardized_smiles(df_base)
            df_base = add_inchikeys(df_base)
            logging.info(f'Length of df: {len(df_base)}')
            logging.info(f'Number of unique InChIKeys: {len(df_base.inchikey.unique())}')
            dfs[aggr_level] = df_base
            df_base.to_csv(f'data/csvs/{data_type}_full_curated_{aggr_level}_level_{target}_ChEMBL34.csv', index=False)
    return dfs['target'], dfs['assay_conditions']

def format_data_for_mtl(df):
    """
    Format data for multi-task learning.
    
    Parameters:
    - df (pd.DataFrame): Input DataFrame.
    
    Returns:
    - pd.DataFrame: Formatted DataFrame.
    """
    pivot_df = df.pivot_table(index='standardized_smiles', 
                              columns='assay_conditions_hash', 
                              values='pchembl_value', 
                              aggfunc='first').fillna(0)
    
    multi_value_df = df[df.duplicated(['standardized_smiles', 'assay_conditions_hash'], keep=False)]
    extra_rows = []
    
    for _, group in multi_value_df.groupby(['standardized_smiles', 'assay_conditions_hash']):
        for val in group['pchembl_value'].values[1:]:  # Skip the first as it's already in pivot_df
            row = {col: 0 for col in pivot_df.columns}
            row[group['assay_conditions_hash'].iloc[0]] = val
            row['standardized_smiles'] = group['standardized_smiles'].iloc[0]
            extra_rows.append(row)
    
    extra_df = pd.DataFrame(extra_rows) if extra_rows else pd.DataFrame(columns=pivot_df.columns)
    
    final_df = pd.concat([pivot_df.reset_index(), extra_df], ignore_index=True)
    final_df = add_inchikeys(final_df)
    
    return final_df

def prep_data(data_type, target):
    """
    Prepare data by loading and processing it.
    
    Parameters:
    - data_type (str): Type of data ('Ki' or 'IC50').
    - target (str): Target identifier.
    """
    df_target, df_ach = load_data(data_type, target)

    df_target = drop_unit_errors(df_target)
    df_ach = drop_unit_errors(df_ach)
    
    df_target = keep_highest_value_per_assay(df_target)
    df_ach = keep_highest_value_per_assay(df_ach)
    
    df_target = drop_duplicates(df_target, 'target')
    df_ach = drop_duplicates(df_ach, 'assay_conditions')
    
    df_mtl = format_data_for_mtl(df_ach)
    
    graphs_target = prep_graphs(df_target)
    graphs_ach = prep_graphs(df_ach)
    graphs_mtl = prep_graphs_mtl(df_mtl)

    if not os.path.exists('data/graphs'):
        os.makedirs('data/graphs')
    
    torch.save(graphs_target, f'data/graphs/graphs_{data_type}_{target}_stl_target_ChEMBL34.pt')
    torch.save(graphs_ach, f'data/graphs/graphs_{data_type}_{target}_stl_ac_ChEMBL34.pt')
    torch.save(graphs_mtl, f'data/graphs/graphs_{data_type}_{target}_mtl_ChEMBL34.pt')

def get_data_classical_ml(data_type,target):

    df_target, df_ach = load_data(data_type, target)

    df_target = drop_unit_errors(df_target)
    df_ach = drop_unit_errors(df_ach)
    
    df_target = keep_highest_value_per_assay(df_target)
    df_ach = keep_highest_value_per_assay(df_ach)
    
    df_target = drop_duplicates(df_target, 'target')
    df_ach = drop_duplicates(df_ach, 'assay_conditions')

    df_target = add_morgan2_fingerprints(df_target)
    df_ach = add_morgan2_fingerprints(df_ach)

    return df_target, df_ach

def split_test_set_from_df_classical_ml(df, test_set_assay_id,OHE_ach=False,OHE_ac=False):
    print('called function')
    df_test = df[df['assay_chembl_id'] == test_set_assay_id]
    df_train = df[df['assay_chembl_id'] != test_set_assay_id]
    test_inchikeys = df_test['inchikey'].tolist()
    df_train = df_train[~df_train['inchikey'].isin(test_inchikeys)]
   
    X_train = df_train['morgan2'].apply(pd.to_numeric, errors='coerce')
    X_test = df_test['morgan2'].apply(pd.to_numeric, errors='coerce')
    X_train = [list(x) for x in X_train]
    X_test = [list(x) for x in X_test]

    y_train = df_train['pchembl_value'].tolist()
    y_test = df_test['pchembl_value'].tolist()
    smiles_train = df_train['standardized_smiles'].tolist()
    smiles_test = df_test['standardized_smiles'].tolist()
    print(f"X_train shape: {len(X_train)}, {len(X_train[0])}")
    return X_train, X_test, y_train, y_test, smiles_train, smiles_test

def add_morgan2_fingerprints(df):
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    smiles = df['standardized_smiles']
    ms = [Chem.MolFromSmiles(smi) for smi in smiles]
    fps = [mfpgen.GetCountFingerprint(mol) for mol in ms]
    df['morgan2'] = fps
    return df


def prep_graphs_mtl(df):
    """
    Prepare graphs for multi-task learning.
    
    Parameters:
    - df (pd.DataFrame): Input DataFrame.
    
    Returns:
    - list: List of graphs.
    """
    PandasTools.AddMoleculeColumnToFrame(df, smilesCol='standardized_smiles', molCol='Mol')
    mask = df['Mol'].apply(lambda x: x.GetNumAtoms() > 1)
    df = df[mask]
    mols = df['Mol'].tolist()
    data = [get_graph_from_mol(mol, index, ALLOWED_ELEMENTS, no_y=True) for index, mol in enumerate(mols)]
    y = torch.tensor(df.iloc[:, 1:-2].values.tolist()).unsqueeze(1)
    outputs_names = list(df.columns)[1:-2]
    inchikeys = df['inchikey'].tolist()
    
    for i in range(len(data)):
        data[i].y = y[i]
        data[i].output_names = outputs_names
        data[i].inchikey = inchikeys[i]
    
    return data

def prep_graphs(df):
    """
    Prepare graphs from DataFrame.
    
    Parameters:
    - df (pd.DataFrame): Input DataFrame.
    
    Returns:
    - list: List of graphs.
    """
    smiles = df['standardized_smiles'].tolist()
    all_mols = [Chem.MolFromSmiles(smi) for smi in smiles]
    mols = [m for m in all_mols if m.GetNumAtoms() > 1]
    error_mol = [m for m in all_mols if m.GetNumAtoms() <= 1]
    data = [get_graph_from_mol(mol, index, ALLOWED_ELEMENTS, no_y=True) for index, mol in enumerate(mols)]
    indices_to_drop = [all_mols.index(m) for m in error_mol]
    
    if indices_to_drop:
        logging.warning('Molecules with invalid atom counts were dropped.')
        df = df.drop(indices_to_drop)
    
    y = torch.tensor(df['pchembl_value'].tolist()).unsqueeze(1)
    inchikeys = df['inchikey'].tolist()
    assay_ids = df['assay_chembl_id'].tolist()
    assay_condition_hashes = df['assay_conditions_hash'].tolist()
    
    for i in range(len(data)):
        data[i].y = y[i]
        data[i].inchikey = inchikeys[i]
        data[i].assay_id = assay_ids[i]
        data[i].assay_condition_hash = assay_condition_hashes[i]
    
    return data

def remove_assay_from_set(data, assay_id):
    """
    Remove assays from the dataset.
    
    Parameters:
    - data (list): List of graph objects.
    - assay_id (str): Assay ID to remove.
    
    Returns:
    - list: Updated list of graph objects.
    """
    return [g for g in data if g.assay_id != assay_id]

def remove_inchikeys_from_set(data, inchikeys):
    """
    Remove molecules based on InChIKeys.
    
    Parameters:
    - data (list): List of graph objects.
    - inchikeys (list): List of InChIKeys to remove.
    
    Returns:
    - list: Updated list of graph objects.
    """
    return [g for g in data if g.inchikey not in inchikeys]

def get_overlapping_inchikeys(data_list):
    """
    Find overlapping InChIKeys in data lists.
    
    Parameters:
    - data_list (list): List of graph objects.
    
    Returns:
    - set: Set of overlapping InChIKeys.
    """
    inchikeys = [set([g.inchikey for g in data]) for data in data_list]
    return set.intersection(*inchikeys)

def overlap_assertions_train_test_val(train, validation, test):
    """
    Check for overlaps between datasets.
    
    Parameters:
    - train (list): Training data.
    - validation (list): Validation data.
    - test (list): Test data.
    """
    inchikeys_train = [g.inchikey for g in train]
    inchikeys_validation = [g.inchikey for g in validation]
    inchikeys_test = [g.inchikey for g in test]
    
    overlap_train_validation = set(inchikeys_train).intersection(set(inchikeys_validation))
    overlap_train_test = set(inchikeys_train).intersection(set(inchikeys_test))
    overlap_validation_test = set(inchikeys_validation).intersection(set(inchikeys_test))
    
    if overlap_train_validation:
        logging.warning(f"Overlap between train and validation sets: {overlap_train_validation}")
    
    if overlap_train_test:
        logging.warning(f"Overlap between train and test sets: {overlap_train_test}")
    
    if overlap_validation_test:
        logging.warning(f"Overlap between validation and test sets: {overlap_validation_test}")

def overlap_assertions(train, test):
    """
    Check for overlaps between datasets.
    
    Parameters:
    - train (list): Training data.
    - test (list): Test data.
    """
    inchikeys_train = [g.inchikey for g in train]
    inchikeys_test = [g.inchikey for g in test]
    
    overlap_train_test = set(inchikeys_train).intersection(set(inchikeys_test))
    
    if overlap_train_test:
        logging.warning(f"Overlap between train and test sets: {overlap_train_test}")

def get_data_splits(data_type, target, test_set_assay_id, distThreshold=0.65, nTest=50):
    """
    Split the data into train and validation sets for target, ACH, and MTL graphs.
    Parameters:
    - data_type (str): The type of data.
    - target (str): The target.
    - test_set_assay_id (int): The assay ID for the test set.
    - distThreshold (float): The distance threshold for assigning graphs to train and validation sets. Default is 0.65.
    - nTest (int): The number of test graphs. Default is 20.
    Returns:
    - data_dict (dict): A dictionary containing the train and validation sets for target, ACH, and MTL graphs.
    """
    file_path = f'data/graphs/graphs_{data_type}_{target}_stl_ac_ChEMBL34.pt'
    if not os.path.exists(file_path):
        prep_data(data_type, target)
    
    graphs_target =  torch.load(f'data/graphs/graphs_{data_type}_{target}_stl_target_ChEMBL34.pt')
    graphs_ach = torch.load(f'data/graphs/graphs_{data_type}_{target}_stl_ac_ChEMBL34.pt')
    graphs_mtl = torch.load(f'data/graphs/graphs_{data_type}_{target}_mtl_ChEMBL34.pt')

    test_set_leave_assay_out = [g for g in graphs_ach if g.assay_id == test_set_assay_id]
    assay_condition_hash_test = [g.assay_condition_hash for g in test_set_leave_assay_out if g.assay_id == test_set_assay_id]
    
    assert len(set(assay_condition_hash_test)) == 1
    assay_condition_hash_test = assay_condition_hash_test[0]

    graphs_target = remove_assay_from_set(graphs_target, test_set_assay_id)
    graphs_ach = [g for g in remove_assay_from_set(graphs_ach, test_set_assay_id) if g.assay_condition_hash == assay_condition_hash_test]

    test_set_inchikeys = [g.inchikey for g in test_set_leave_assay_out]
    graphs_target = remove_inchikeys_from_set(graphs_target, test_set_inchikeys)
    graphs_ach = remove_inchikeys_from_set(graphs_ach, test_set_inchikeys)
    graphs_mtl = remove_inchikeys_from_set(graphs_mtl, test_set_inchikeys)

    logging.info(f'Assay condition hash for test set: {assay_condition_hash_test}')
    data_dict = {'test_set_leave_assay_out': test_set_leave_assay_out}

    #scale nTest to size; ach will get 20, target will get 20*factor_larger
    target_size_factor = len(graphs_target) / len(graphs_ach)
    logging.info('Split data Target')
    train_graphs_target, val_graphs_target = assignUsingClusters(graphs_target, distThreshold, nTest = int(nTest * target_size_factor))

    logging.info('Split data ACH')
    train_graphs_ach, val_graphs_ach = assignUsingClusters(graphs_ach, distThreshold, nTest)

    ach_val_inchikeys = [g.inchikey for g in val_graphs_ach]
    train_graphs_mtl = remove_inchikeys_from_set(graphs_mtl, ach_val_inchikeys)
    val_graphs_mtl = [g for g in graphs_mtl if g not in train_graphs_mtl]

    ach_inchikeys = [g.inchikey for g in graphs_ach]
    train_graphs_target_to_ach = [g for g in train_graphs_target if g.inchikey in ach_inchikeys and g.assay_condition_hash == assay_condition_hash_test]
    val_graphs_target_to_ach = [g for g in val_graphs_target if g.inchikey in ach_inchikeys and g.assay_condition_hash == assay_condition_hash_test]

    logging.info('Split data finetune')
    logging.info(f'N Val graphs: {len(val_graphs_target_to_ach)}')
    logging.info(f'N Train graphs: {len(train_graphs_target_to_ach)}')
    val_percentage = len(val_graphs_target_to_ach) / len(train_graphs_target_to_ach) * 100
    logging.info(f'Val percentage: {round(val_percentage, 2)}%')

    data_dict.update({
        'train_graphs_target': train_graphs_target,
        'val_graphs_target': val_graphs_target,
        'train_graphs_mtl': train_graphs_mtl,
        'val_graphs_mtl': val_graphs_mtl,
        'train_graphs_ach': train_graphs_ach,
        'val_graphs_ach': val_graphs_ach,
        'train_graphs_target_to_ach': train_graphs_target_to_ach,
        'val_graphs_target_to_ach': val_graphs_target_to_ach
    })

    for key in ['train_graphs_target', 'val_graphs_target', 'train_graphs_ach', 'val_graphs_ach', 'train_graphs_mtl', 'val_graphs_mtl', 'train_graphs_target_to_ach', 'val_graphs_target_to_ach']:
        overlap_assertions(data_dict[key], data_dict['test_set_leave_assay_out'])
    logging.info('Confirmed no overlap between splits')

    return data_dict, assay_condition_hash_test

def clusterData(dmat, threshold, clusterSizeThreshold):
    """
    Clusters the data based on a distance matrix.

    Args:
        dmat (list): The distance matrix.
        threshold (float): The threshold for clustering.
        clusterSizeThreshold (int): The minimum size of a cluster.

    Returns:
        list: A list of large clusters.

    Raises:
        ValueError: If no clusters are found.
    """

    nfps = len(dmat)
    symmDmat = []

    for i in range(1, nfps):
        symmDmat.extend(dmat[i, :i])
    cs = Butina.ClusterData(symmDmat,
                            nfps,
                            threshold,
                            isDistData=True,
                            reordering=True)
    cs = sorted(cs, key=lambda x: len(x), reverse=True)

    largeClusters = [list(c) for c in cs if len(c) >= clusterSizeThreshold]
    if not largeClusters:
        raise ValueError("No clusters found.")
    logging.info(f'Found {len(largeClusters)} large clusters')

    for c in cs:
        if len(c) >= clusterSizeThreshold:
            continue
        for idx in c:
            closest = -1
            minD = LARGE_DISTANCE
            for cidx, clust in enumerate(largeClusters):
                for elem in clust:
                    d = dmat[idx, elem]
                    if d < minD:
                        closest = cidx
                        minD = d
            assert closest > -1
            largeClusters[closest].append(idx)

    return largeClusters

def smiles_to_dmat(smiles):
    """
    Convert a list of SMILES strings into a distance matrix.

    Parameters:
    - smiles (list): A list of SMILES strings.

    Returns:
    - dmat (numpy.ndarray): A distance matrix representing the pairwise similarity between the molecules.
    """

    ms = [Chem.MolFromSmiles(x) for x in smiles]
    fps = get_fps(ms)
    dmat = np.zeros((len(fps), len(fps)), float)
    for i, fp in enumerate(fps):
        if i == len(fps) - 1:
            break
        ds = np.array(DataStructs.BulkTanimotoSimilarity(fp, fps[i + 1:], returnDistance=1))
        dmat[i, i + 1:] = ds
        dmat[i + 1:, i] = ds
    return dmat

def get_fps(ms, generator=None):
    """
    Generate fingerprints for a list of molecules.

    Parameters:
        ms (list): A list of molecules.
        generator (object, optional): A fingerprint generator object. If not provided, a default Morgan fingerprint generator with radius 3 will be used.

    Returns:
        list: A list of fingerprints generated for each molecule in the input list.
    """

    if generator is None:
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=3)
    return [generator.GetFingerprint(x) for x in ms]

def assignUsingClusters(graphs, threshold=0.65, nTest=20, clusterSizeThreshold=5):
    """
    Assigns graphs to training and validation sets using clusters.
    Args:
        graphs (list): A list of graphs.
        threshold (float, optional): The threshold value for clustering. Defaults to 0.65.
        nTest (int, optional): The number of graphs to assign to the validation set. Defaults to 20.
        clusterSizeThreshold (int, optional): The minimum size of a cluster. Defaults to 5.
    Returns:
        tuple: A tuple containing two lists - train_graphs and val_graphs.
            train_graphs (list): A list of graphs assigned to the training set.
            val_graphs (list): A list of graphs assigned to the validation set.
    """

    smiles = [g.smiles for g in graphs]
    dmat = smiles_to_dmat(smiles)
    largeClusters = clusterData(dmat, threshold, clusterSizeThreshold)
    
    test = []
    cluster_indices = [0] * len(largeClusters)  # Keep track of the index within each cluster

    while len(test) < nTest:
        for clus_idx, clus in enumerate(largeClusters):
            if cluster_indices[clus_idx] < len(clus):
                test.append(clus[cluster_indices[clus_idx]])
                cluster_indices[clus_idx] += 1
                if len(test) >= nTest:
                    break
    val_graphs = [g for i, g in enumerate(graphs) if i in test]
    train_graphs = [g for i, g in enumerate(graphs) if i not in test]
    return train_graphs, val_graphs

