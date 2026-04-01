# Copyright (C) 2025 - 2026 ETH Zurich, Carl Schiebroek

import logging
import uuid
import argparse
from src.models import BaseModelTrainer
from src.data_utils import get_data_splits
import pickle
import os

def configure_logging(args): 
    if not os.path.exists('logs/'):
        os.mkdir('logs/')
    models = '_'.join(args.models)
    log_filename = f"logs/{args.target}_{args.test_set_assay_id}_{args.model_seed}_{models}_log.log"

    logging.basicConfig(
        filename=log_filename,
        filemode='a',
        format='%(asctime)s - %(levelname)s - %(message)s',
        level=logging.INFO
    )

def main(args):
    configure_logging(args)

    # Load data splits
    data_dict,assay_condition_hash_test = get_data_splits(data_type=args.data_type, target=args.target, test_set_assay_id=args.test_set_assay_id)
    if len(data_dict["train_graphs_ach"]) < 500:
        logging.info(f"Skipping model training as the number of training samples ({len(data_dict['train_graphs_ach'])}) is less than 500")
        return None
    if "target" in args.models:
        logging.info(" \n \n \nProcessing model: target \n")
        process_model(data_dict, args, "target", assay_condition_hash_test)
    if "ach" in args.models:
        logging.info(" \n \n \nProcessing model: ach \n")
        process_model(data_dict, args, "ach", assay_condition_hash_test)
    if "mtl" in args.models:
        logging.info(" \n \n \nProcessing model: mtl \n")
        process_model(data_dict, args, "mtl", assay_condition_hash_test)


def process_model(data_dict: dict, args: argparse.Namespace, model_type: str, assay_condition_hash_test: str) -> str: 
    model_params = {
    "in_channels": 23,  
    "hidden_channels": 200,
    "num_layers": 5,
    "num_timesteps": 2,
    "edge_dim": 11,  
    "dropout": 0.3,
    }
    model_uuid = str(uuid.uuid4())
    model = BaseModelTrainer(sandbox=args.sandbox, seed=args.model_seed, train_data=data_dict["train_graphs_" + model_type], val_data=data_dict["val_graphs_" + model_type], name=model_uuid,model_params=model_params)
    if model_type == "mtl":
        model.finetune_ach = assay_condition_hash_test
        logging.info(f"Set ACH for validation set to {assay_condition_hash_test}")

    # Train and validate model
    model.train_and_validate(num_epochs=args.epochs, save_models=True)
    
    # Get predictions and save results
    results, stats = model.get_all_preds(data_dict)
    with open('results.pkl', 'wb') as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open('stats.pkl', 'wb') as f:
        pickle.dump(stats, f, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', type=str, required=True)
    parser.add_argument('--data_type', type=str, required=True)
    parser.add_argument('--test_set_assay_id', type=str, required=True)
    parser.add_argument('--model_seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--models', type=str, nargs='+', default=["target", "ach", "mtl"])
    parser.add_argument('--sandbox', action='store_true', help='Run in sandbox mode')
    args = parser.parse_args()
    main(args)
