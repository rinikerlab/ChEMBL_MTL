# Copyright (C) 2025 - 2026 ETH Zurich, Carl Schiebroek
from src.data_utils import get_data_classical_ml,split_test_set_from_df_classical_ml
from src.rf_utils import train_RFR
import logging
import pickle
import argparse


parser = argparse.ArgumentParser()
parser.add_argument('--target', type=str, help='target', required=True)
parser.add_argument('--data_type', type=str, help='data_type', required=True)
parser.add_argument('--test_set_assay_id', type=str, help='test_set_id', required=True)
parser.add_argument('--model_seed', type=int, default=42)
args = parser.parse_args()


target = args.target
data_type = args.data_type
test_set = args.test_set_assay_id
model_seed = args.model_seed

print(f"Processing target: {target}, data_type: {data_type}")
df_target,df_ach = get_data_classical_ml(data_type, target)
df_test = df_ach[df_ach['assay_chembl_id'] == test_set]
assay_conditions_hash = df_test['assay_conditions_hash'].values[0]
df_ach = df_ach[df_ach['assay_conditions_hash'] == assay_conditions_hash]
print(f"Length of df_ach: {len(df_ach)}")
print(f"Length of df_target: {len(df_target)}")

X_train_ach, X_test, y_train_ach, y_test, smiles_train_ach, smiles_test = split_test_set_from_df_classical_ml(df_ach,test_set)
X_train_target, _, y_train_target, _, smiles_train_target, _ = split_test_set_from_df_classical_ml(df_target,test_set)
        #now train the models
# Process models
logging.info(" \n \n \nProcessing model: target \n")

logging.info("Processing model: target")
results_target, stats_target,model_target = train_RFR(X_train=X_train_target,y_train=y_train_target,X_test=X_test,y_test=y_test,smiles_lao=smiles_test,smiles_train=smiles_train_target,model_seed=model_seed)
logging.info("Processing model: ach")
results_ach, stats_ach,model_ach = train_RFR(X_train=X_train_ach,y_train=y_train_ach,X_test=X_test,y_test=y_test,smiles_lao=smiles_test,smiles_train=smiles_train_ach,model_seed=model_seed)

#save to pickles
# Get predictions and save results
with open('results_target.pkl', 'wb') as f:
        pickle.dump(results_target, f, protocol=pickle.HIGHEST_PROTOCOL)
with open('stats_target.pkl', 'wb') as f:
        pickle.dump(stats_target, f, protocol=pickle.HIGHEST_PROTOCOL)
with open('results_ach.pkl', 'wb') as f:
        pickle.dump(stats_ach, f, protocol=pickle.HIGHEST_PROTOCOL)
with open('stats.pkl', 'wb') as f:
        pickle.dump(stats_ach, f, protocol=pickle.HIGHEST_PROTOCOL)

