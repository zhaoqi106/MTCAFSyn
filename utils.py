import os
import random
import warnings
from typing import Dict
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import mean_squared_error, r2_score

def set_seed(seed: int, deterministic: bool=True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pearson = float(stats.pearsonr(y_true, y_pred)[0]) if y_true.size > 1 else float('nan')
        spearman = float(stats.spearmanr(y_true, y_pred)[0]) if y_true.size > 1 else float('nan')
    return {'MSE': mse, 'RMSE': rmse, 'R2': r2, 'Pearson': pearson, 'Spearman': spearman}

def format_regression_metrics(prefix: str, m: Dict[str, float]) -> str:
    return f"{prefix}Reg MSE={m['MSE']:.6f} RMSE={m['RMSE']:.6f} R2={m['R2']:.6f} Pearson={m['Pearson']:.6f} Spearman={m['Spearman']:.6f}"

def init_regression_results_csv(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pd.DataFrame(columns=['epoch', 'MSE', 'RMSE', 'R2', 'Pearson', 'Spearman']).to_csv(path, index=False)

def _upsert_result_row(path: str, row: Dict, columns) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    columns = list(columns)
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        try:
            df = pd.read_csv(path)
        except Exception:
            df = pd.DataFrame(columns=columns)
    else:
        df = pd.DataFrame(columns=columns)
    for c in columns:
        if c not in df.columns:
            df[c] = np.nan
    df = df.loc[:, columns]
    if 'epoch' in df.columns:
        df = df[df['epoch'].astype(str) != str(int(row['epoch']))]
    df = pd.concat([df, pd.DataFrame([row], columns=columns)], ignore_index=True)
    df['epoch'] = pd.to_numeric(df['epoch'], errors='coerce')
    df = df.sort_values('epoch', kind='stable').reset_index(drop=True)
    df.to_csv(path, index=False)

def append_regression_test_result(path: str, epoch: int, m: Dict[str, float]) -> None:
    columns = ['epoch', 'MSE', 'RMSE', 'R2', 'Pearson', 'Spearman']
    row = {'epoch': int(epoch), 'MSE': m['MSE'], 'RMSE': m['RMSE'], 'R2': m['R2'], 'Pearson': m['Pearson'], 'Spearman': m['Spearman']}
    _upsert_result_row(path, row, columns)

def move_batch_to_device(batch: Dict, device: torch.device, non_blocking: bool=False) -> Dict:

    def move(value):
        if isinstance(value, dict):
            return {k: move(v) for k, v in value.items()}
        if isinstance(value, list):
            return [move(v) for v in value]
        if isinstance(value, tuple):
            return tuple((move(v) for v in value))
        if hasattr(value, 'to'):
            try:
                return value.to(device, non_blocking=non_blocking)
            except TypeError:
                return value.to(device)
        return value
    return {key: move(value) for key, value in batch.items()}
