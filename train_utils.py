# -*- coding: utf-8 -*-
"""
Training, evaluation, and prediction helper functions.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train_one_epoch(model, loader, optimizer, criterion, device, mean_val, std_val):
    """Run one training epoch."""
    model.train()
    total_loss = 0.0
    for d in loader:
        d = d.to(device)
        optimizer.zero_grad()
        pred, _ = model(d.x, d.edge_index, d.edge_attr, d.batch, d.global_feat)
        y_norm = (d.y.view(-1) - mean_val) / std_val
        loss = criterion(pred.view(-1), y_norm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * d.num_graphs
    return total_loss / len(loader.dataset)


def evaluate_mae(model, loader, device, mean_val, std_val):
    """Evaluate MAE on validation/test set."""
    model.eval()
    all_preds, all_ys = [], []
    with torch.no_grad():
        for d in loader:
            d = d.to(device)
            pred, _ = model(d.x, d.edge_index, d.edge_attr, d.batch, d.global_feat)
            all_preds.append(pred.cpu().numpy() * std_val + mean_val)
            all_ys.append(d.y.cpu().numpy())
    return mean_absolute_error(np.concatenate(all_ys), np.concatenate(all_preds))


def get_gnn_predictions(loader, model, device, mean_val, std_val):
    """Get predictions, true values, and SMILES list (requires labels)."""
    model.eval()
    preds, ys, smiles_list = [], [], []
    with torch.no_grad():
        for d in loader:
            d = d.to(device)
            pred, _ = model(d.x, d.edge_index, d.edge_attr, d.batch, d.global_feat)
            preds.append(pred.cpu().numpy() * std_val + mean_val)
            ys.append(d.y.cpu().numpy())
            smiles_list.extend(d.smiles)
    return np.concatenate(preds).flatten(), np.concatenate(ys).flatten(), smiles_list


def get_gnn_predictions_inference(loader, model, device, mean_val, std_val):
    """Get predictions and SMILES list only (no true labels needed, used during inference)."""
    model.eval()
    preds, smiles_list = [], []
    with torch.no_grad():
        for d in loader:
            d = d.to(device)
            pred, _ = model(d.x, d.edge_index, d.edge_attr, d.batch, d.global_feat)
            preds.append(pred.cpu().numpy() * std_val + mean_val)
            smiles_list.extend(d.smiles)
    return np.concatenate(preds).flatten(), smiles_list


def save_predictions_to_csv(smiles_list, y_true, y_pred, save_path):
    """Save true and predicted values to CSV."""
    df_res = pd.DataFrame({
        'SMILES': smiles_list,
        'True_RI': y_true,
        'Predicted_RI': y_pred,
        'Absolute_Error': np.abs(y_true - y_pred)
    })
    df_res.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"[Result] Predictions exported to: {save_path}")


def save_predictions_inference_to_csv(smiles_list, y_pred, save_path, stds=None):
    """Save inference predictions to CSV (optional standard deviation)."""
    data = {
        'SMILES': smiles_list,
        'Predicted_RI': y_pred,
    }
    if stds is not None:
        data['Std_Dev'] = stds
    df_res = pd.DataFrame(data)
    df_res.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"[Result] Inference results exported to: {save_path}")
