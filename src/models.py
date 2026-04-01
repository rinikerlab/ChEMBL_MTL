# Copyright (C) 2025 - 2026 ETH Zurich, Carl Schiebroek

import os
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau, ExponentialLR
from torch_geometric.loader import DataLoader
from torch_geometric.nn.models import AttentiveFP
import numpy as np
import random
import pickle

from pathlib import Path
from torch.optim import Adam

import logging

from src.stats_stuff import get_stats

# Configure logging

DEFAULT_MODEL_PARAMS = {
    "in_channels": 23,  
    "hidden_channels": 200,
    "num_layers": 5,
    "num_timesteps": 2,
    "edge_dim": 11,  
    "dropout": 0.3
}

DEFAULT_TRAINING_CONFIGS = {
    "lr": 1e-3,
    "batch_size": 32,
    "gamma": 0.99,
    "scheduler": "ReduceLROnPlateau",  
}

DEFAULT_FINETUNE_CONFIGS = {
    "lr": 1e-3,
    "batch_size": 32,
    "gamma": 0.99,
    "scheduler": "ReduceLROnPlateau",  
}

def check_dict(dictionary, required_keys):
    """Check if the dictionary contains all required keys."""
    if not isinstance(dictionary, dict):
        raise ValueError('Input is not a dictionary')
    if not all(key in dictionary for key in required_keys):
        raise ValueError(f'Dictionary does not contain all the necessary keys: {required_keys}')

class BaseModelTrainer:
    """
    BaseModelTrainer is a class for training, validating, and making predictions with AttentiveFP models
    for chemical property prediction tasks.
    The class supports both single-output and multi-output models, as well as fine-tuning for
    specific assay endpoints. It includes functionality for early stopping, learning rate scheduling,
    and model checkpointing.
    Parameters
    ----------
    model_params : dict, optional
        Dictionary containing model hyperparameters. Defaults to DEFAULT_MODEL_PARAMS.
        Expected keys: 'in_channels', 'hidden_channels', 'edge_dim', 'num_layers', 
        'num_timesteps', 'dropout'.
    training_configs : dict, optional
        Dictionary containing training configurations. Defaults to DEFAULT_TRAINING_CONFIGS.
        Expected keys: 'lr', 'batch_size', 'scheduler', 'gamma'.
    sandbox : bool, optional
        If True, uses a sandbox directory for outputs. Defaults to True.
    verbose : bool, optional
        If True, enables INFO level logging. Defaults to True.
    name : str, optional
        Name identifier for the model. Defaults to 'default'.
    seed : int, optional
        Random seed for reproducibility. Defaults to 42.
    train_data : torch_geometric.data.Dataset, optional
        Training dataset. Defaults to None.
    val_data : torch_geometric.data.Dataset, optional
        Validation dataset. Defaults to None.
    finetune_ach : str, optional
        Specific assay endpoint to fine-tune the model on. Defaults to None.
    Attributes
    ----------
    model : torch.nn.Module
        The AttentiveFP model instance.
    path : str
        Base path for saving outputs.
    model_path : str
        Full path to save/load the model.
    outputs : int
        Number of output dimensions.
    preds_path : str
        Path where predictions are stored.
    Methods
    -------
    set_verbose(verbose)
        Set the verbosity level for logging.
    set_seed(seed)
        Set the random seed for reproducibility.
    set_path(sandbox)
        Set the working directory based on sandbox mode.
    create_dirs()
        Create necessary directories for saving models and results.
    create_model()
        Create or load the model based on the existence of a saved model.
    load_model()
        Load a saved model.
    save_model()
        Save the current model.
    train_and_validate(num_epochs, save_models, es_patience, save_losses, device)
        Train and validate the model.
    train(loader, model, optimizer, device)
        Run the training loop.
    validate(loader, model, device)
        Run the validation loop.
    compute_weighted_loss(data, predictions, validation_mode)
        Compute the weighted loss based on the predictions and ground truth.
    get_predictions(data)
        Get predictions from the model.
    get_all_preds(data_dict)
    """
    def __init__(self, model_params=DEFAULT_MODEL_PARAMS, training_configs=DEFAULT_TRAINING_CONFIGS, sandbox=True, verbose=True, name='default', seed=42, train_data=None, val_data=None, finetune_ach=None):
        self.set_verbose(verbose)
        self.set_seed(seed)
        self.seed = seed
        check_dict(model_params, DEFAULT_MODEL_PARAMS.keys())
        check_dict(training_configs, DEFAULT_TRAINING_CONFIGS.keys())
        self.set_path(sandbox)
        self.name = name 
        self.model_path = self.path + f'models/{self.name}.pt'
        self.create_dirs()
        self.train_data = train_data
        self.val_data = val_data
        self.outputs = train_data[0].y.shape[-1] if train_data is not None else 1
        self.model_params = model_params
        self.create_model()
        self.training_configs = training_configs
        self.finetune_ach = finetune_ach
        self.preds_path = None

        logging.info(f"Model parameters: {self.model_params}")
        logging.info(f"Training configurations: {self.training_configs}")
        logging.info(f"Name: {self.name}")
        logging.info(f"Seed: {self.seed}")
        logging.info(f"Outputs: {self.outputs}")
        logging.info(f"Path: {self.path}")
        logging.info(f"Finetune ACH: {self.finetune_ach}")

    def set_verbose(self, verbose):
        """Set the verbosity level for logging."""
        if verbose:
            logging.getLogger().setLevel(logging.INFO)
        else:
            logging.getLogger().setLevel(logging.WARNING)

    @staticmethod
    def set_seed(seed: int):
        """Set the random seed for reproducibility."""
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            np.random.seed(seed)
            random.seed(seed)
            torch.use_deterministic_algorithms(True)
            logging.info(f'Seed set to {seed}')
        else:
            logging.warning('Seed is set to None. Results will not be reproducible.')

    def set_path(self, sandbox: bool):
        """Set the working directory based on sandbox mode."""
        self.path = 'sandbox/' if sandbox else ''
        logging.info(f'Path set to {self.path}')

    def create_dirs(self):
        """Create necessary directories for saving models and results."""
        directories = ['models', 'training']
        for directory in directories:
            Path(self.path + directory).mkdir(parents=True, exist_ok=True)
        logging.info('Directories created')

    def create_model(self):
        """Create or load the model based on the existence of a saved model."""
        if os.path.exists(self.model_path):
            logging.info(f'Loading model {self.name}')
            self.load_model()
        else:
            logging.info(f'Creating model {self.name}')
            self.model = AttentiveFP(
                in_channels=self.model_params["in_channels"], 
                hidden_channels=self.model_params["hidden_channels"], 
                out_channels=self.outputs,
                edge_dim=self.model_params["edge_dim"], 
                num_layers=self.model_params["num_layers"], 
                num_timesteps=self.model_params["num_timesteps"],
                dropout=self.model_params["dropout"]
            )

    def load_model(self):
        """Load a saved model."""
        try:
            self.model = torch.load(self.model_path)
            logging.info(f'Model {self.name} loaded from {self.model_path}')
        except FileNotFoundError:
            logging.error(f'Model file {self.model_path} not found.')
            raise

    def save_model(self):
        """Save the current model."""
        torch.save(self.model, self.model_path)
        logging.info(f'Model {self.name} saved to {self.model_path}')


    def train_and_validate(self, num_epochs=1000, save_models=False, es_patience=200, save_losses=True, device=None):
        """Train and validate the model."""
        torch.manual_seed(self.seed)
        train_loader = DataLoader(self.train_data, batch_size=self.training_configs["batch_size"], shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(self.val_data, batch_size=self.training_configs["batch_size"], shuffle=True, num_workers=0, pin_memory=True)
        logging.info(f'Training {self.name} for {num_epochs} epochs on device {device}, with batch size {self.training_configs["batch_size"]}')
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else device
        logging.info(f'Using device: {device}')

        min_val_loss = float('inf')
        min_train_loss = float('inf')

        train_losses, val_losses = [], []

        optimizer = Adam(self.model.parameters(), lr=self.training_configs["lr"], weight_decay=1e-5)
        logging.info(f'Optimizer: Adam, Learning Rate: {self.training_configs["lr"]}')

        scheduler = self._get_scheduler(optimizer)
        logging.info(f'Using {self.training_configs["scheduler"]} scheduler with gamma {self.training_configs["gamma"]}')

        counter = 0
        for epoch in range(num_epochs):
            train_loss = self.train(train_loader, self.model, optimizer, device)
            val_loss = self.validate(val_loader, self.model, device)
            train_losses.append(train_loss)
            val_losses.append(val_loss)

            if save_losses:
                self._save_losses(train_losses, val_losses)
            if scheduler is not None:
                scheduler.step(val_loss if self.training_configs["scheduler"] == "ReduceLROnPlateau" else None)

            logging.info(f'Epoch {epoch + 1}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
            
            if val_loss < min_val_loss:
                min_val_loss = val_loss
                if save_models:
                    self.save_model()

            if train_loss < min_train_loss:
                min_train_loss = train_loss

            if val_loss > min_val_loss and train_loss > min_train_loss:
                counter += 1
                if counter > es_patience:
                    logging.info(f'Early stopping at epoch {epoch + 1}')
                    break
            else:
                counter = 0

        self.load_model()

        return train_losses, val_losses

    def _get_scheduler(self, optimizer):
        """Get the learning rate scheduler based on the configuration."""
        if self.training_configs["scheduler"] == "ReduceLROnPlateau":
            return ReduceLROnPlateau(optimizer, patience=2, factor=self.training_configs["gamma"],verbose=True)
        elif self.training_configs["scheduler"] == "ExponentialLR":
            return ExponentialLR(optimizer, gamma=self.training_configs["gamma"], verbose=True)
        elif self.training_configs["scheduler"] == None:
            return None
        else:
            logging.warning(f"Scheduler {self.training_configs['scheduler']} not recognized. Defaulting to ReduceLROnPlateau.")
            return ReduceLROnPlateau(optimizer, patience=2, factor=self.training_configs["gamma"])

    def _save_losses(self, train_losses, val_losses):
        """Save training and validation losses."""
        train_loss_path = f'{self.path}training/{self.name}_train_losses.pkl'
        val_loss_path = f'{self.path}training/{self.name}_val_losses.pkl'
        with open(train_loss_path, 'wb') as f:
            pickle.dump(train_losses, f)
        with open(val_loss_path, 'wb') as f:
            pickle.dump(val_losses, f)
        logging.info(f'Training and validation losses saved to {train_loss_path} and {val_loss_path}')

    def train(self, loader, model, optimizer, device):
        """Run the training loop."""
        model.train()
        model.to(device)
        total_loss = total_examples = 0
        for data in loader:
            data = data.to(device, non_blocking=True)
            optimizer.zero_grad()
            out = model(data.x, data.edge_index, data.edge_attr, data.batch)
            loss, n_labels = self.compute_weighted_loss(data, out, validation_mode=False)  # Training mode
            if n_labels == 0:
                continue
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * data.num_graphs
            total_examples += data.num_graphs

        return np.sqrt(total_loss / total_examples)

    def validate(self, loader, model, device):
        """Run the validation loop."""
        model.eval()
        model.to(device)
        total_loss = total_examples = 0
        with torch.no_grad():
            for data in loader:
                data = data.to(device, non_blocking=True)
                out = model(data.x, data.edge_index, data.edge_attr, data.batch)
                loss, n_labels = self.compute_weighted_loss(data, out, validation_mode=True)  # Validation mode
                if n_labels == 0:
                    continue
                total_loss += loss.item() * data.num_graphs
                total_examples += data.num_graphs
        return np.sqrt(total_loss / total_examples)

    def compute_weighted_loss(self, data, predictions, validation_mode=False):
        """Compute the weighted loss based on the predictions and ground truth."""
        if self.outputs == 1:
            loss = F.mse_loss(predictions, data.y.view(-1, 1))
            return loss, len(data.y)
        
        # During validation, if finetune_ach is set, compute only the finetune loss
        if validation_mode and self.finetune_ach is not None:
            return self._compute_finetune_loss(data, predictions)
        
        # Otherwise, compute the loss over all outputs
        return self._compute_multi_output_loss(data, predictions)

    def _compute_finetune_loss(self, data, predictions):
        """Compute loss for fine-tuning with specific output."""
        i = data.output_names[0].index(self.finetune_ach)
        y_tmp = data.y[:, i]
        out_tmp = predictions[:, i]
        present_label_indices = torch.nonzero(y_tmp != 0, as_tuple=False).view(-1)
        if len(present_label_indices) > 0:
            out_tmp_present = out_tmp[present_label_indices]
            y_tmp_present = y_tmp[present_label_indices]
            loss_tmp_present = F.mse_loss(out_tmp_present, y_tmp_present)
            return loss_tmp_present, len(present_label_indices)
        return 0, 0

    def _compute_multi_output_loss(self, data, predictions):
        """Compute loss when multiple outputs are present."""
        non_zero_mask = data.y != 0
        present_label_indices = non_zero_mask.nonzero(as_tuple=True)
        if len(present_label_indices[0]) == 0:
            return 0, 0
        out_tmp_present = predictions[present_label_indices]
        y_tmp_present = data.y[present_label_indices]
        loss = F.mse_loss(out_tmp_present, y_tmp_present, reduction='sum')
        weighted_loss = loss / non_zero_mask.sum()
        return weighted_loss, non_zero_mask.sum()

    def get_predictions(self, data):
        """Get predictions from the model."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()
        predictions, ys, smiles = [], [], []
        self.model.to(device)
        test_loader = DataLoader(data, batch_size=32, shuffle=False, pin_memory=True)
        with torch.no_grad():
            for data in test_loader:
                data = data.to(device, non_blocking=True)
                out = self.model(data.x, data.edge_index, data.edge_attr, data.batch)
                preds, labels, smi = self._extract_predictions(data, out)
                predictions.extend(preds)
                ys.extend(labels)
                smiles.extend(smi)
        return predictions, ys, smiles

    def _extract_predictions(self, data, out):
        """Helper function to extract predictions and labels."""
        if self.outputs == 1:
            return (out.detach().cpu().numpy().flatten(), 
                    data.y.detach().cpu().numpy().flatten(), 
                    data.smiles)
        if self.finetune_ach is not None:
            return self._extract_finetune_predictions(data, out)
        return self._extract_multi_output_predictions(data, out)

    def _extract_finetune_predictions(self, data, out):
        """Extract predictions for fine-tuning scenario."""
        finetune_idx = self.train_data[0].output_names.index(self.finetune_ach)
        y_tmp = data.y[:, finetune_idx] if len(data.y.shape) > 1 else data.y
        out_tmp = out[:, finetune_idx]
        present_label_indices = torch.nonzero(y_tmp != 0, as_tuple=False).view(-1)
        out_tmp_present = out_tmp[present_label_indices]
        y_tmp_present = y_tmp[present_label_indices]
        return (out_tmp_present.detach().cpu().numpy().flatten(), 
                y_tmp_present.detach().cpu().numpy().flatten(), 
                data.smiles)

    def _extract_multi_output_predictions(self, data, out):
        """Extract predictions when multiple outputs are present."""
        non_zero_mask = data.y != 0
        present_label_indices = non_zero_mask.nonzero(as_tuple=True)
        out_tmp_present = out[present_label_indices]
        y_tmp_present = data.y[present_label_indices]
        return (out_tmp_present.detach().cpu().numpy().flatten(), 
                y_tmp_present.detach().cpu().numpy().flatten(), 
                data.smiles)
    
    def get_all_preds(self, data_dict):
        """
        Get predictions for all datasets and calculate statistics.

        Args:
            data_dict (dict): A dictionary containing the datasets.

        Returns:
            tuple: A tuple containing the predictions and statistics for each dataset.

        Raises:
            None

        """
        tmp_finetune_ach = self.finetune_ach
        preds_lao, ys_lao, smiles_lao = self.get_predictions(data=data_dict["test_set_leave_assay_out"])
        preds_val, ys_val, smiles_val = self.get_predictions(data=self.val_data)
        self.finetune_ach = None
        preds_train, ys_train, smiles_train = self.get_predictions(data=self.train_data)
        self.finetune_ach = tmp_finetune_ach

        results = {
            "test_set_leave_assay_out": (preds_lao, ys_lao, smiles_lao),
            "train_set": (preds_train, ys_train, smiles_train),
            "val_set": (preds_val, ys_val, smiles_val),
        }
        stats_results = {}
        for key in results.keys():
            stats_results[key] = get_stats(results[key][1], results[key][0])
        return results, stats_results


