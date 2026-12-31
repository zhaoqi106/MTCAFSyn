import gc
import os
import numpy as np
import torch
import torch.nn as nn
from dataloader import build_dataloaders
from model import MTCAFSyn
from utils import set_seed, move_batch_to_device, regression_metrics, format_regression_metrics, init_regression_results_csv, append_regression_test_result

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(os.path.dirname(SCRIPT_DIR), 'dataset', 'NCI-ALMANAC')
SPLITS = ('random', 'drug', 'cell', 'both')
SEEDS = (0, 1, 2, 3, 42)
EXPRESSION_CSV = os.path.join(DATA_ROOT, 'expression.csv')
CNV_CSV = os.path.join(DATA_ROOT, 'CNV.csv')
MUTATION_CSV = os.path.join(DATA_ROOT, 'mutation.csv')
DRUGID_NPY = os.path.join(DATA_ROOT, 'Drugid.npy')
SMILES_FEATURE_CSV = os.path.join(DATA_ROOT, 'SMILES.csv')
FINGERPRINT_CSV = os.path.join(DATA_ROOT, 'fingerprint.csv')
GRAPH_NPY = os.path.join(DATA_ROOT, 'graph1.npy')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'results')
MAX_EPOCHS = 200
EARLY_STOPPING_PATIENCE = 20
LEARNING_RATE = 5e-05
WEIGHT_DECAY = 0.0
USE_AMP = True
NUM_WORKERS = 0
PIN_MEMORY = torch.cuda.is_available()
HIDDEN_DIM = 128
AUTO_MAX_DRUG_NODES = True
MAX_DRUG_NODES = 114
CELL_TOKENS = 126
GINE_LAYERS = 3
GINE_MLP_EXPANSION = 2
GINE_DROPOUT = 0.1
GINE_TRAIN_EPS = True
CELL_TRANSFORMER_HEADS = 8
HIDDEN_DROPOUT = 0.1
CNN_DROPOUT = 0.2
TRI_H_DIM = 64
TRI_RANK = 4
TRI_GLIMPSE = 2
TRI_CONTEXT_DIM = 64
TRI_DROPOUT_CELL = 0.5
TRI_DROPOUT_DRUG = 0.2
TRI_FUSION_DROPOUT = 0.5
MODALITY_FC_DIM = 2560
HEAD_DROPOUT = 0.2
SMILES_BOTTLENECK_DIM = 256
FINGERPRINT_BOTTLENECK_DIM = 512
AUX_FEATURE_DROPOUT = 0.2
CELL_ADAPTER_KERNEL = 3
CELL_ADAPTER_DROPOUT = 0.1
PAIR_RESIDUAL_DIM = 256
PAIR_RESIDUAL_DROPOUT = 0.1
REFERENCE_BATCH_SIZE_PER_GPU = 384
MAX_TRAIN_BATCH_SIZE_PER_GPU = 384
MAX_EVAL_BATCH_SIZE_PER_GPU = 128
LOW_MEMORY_BATCH_SIZE = 16
EVAL_BUDGET_MULTIPLIER = 2.0
GPU_IDS = list(range(min(4, torch.cuda.device_count())))
GPU_COUNT = len(GPU_IDS)


def prepare_batch(batch, device, cell_bank, smiles_bank, fingerprint_bank):
    batch = move_batch_to_device(batch, device, non_blocking=device.type == 'cuda')
    cell_index = batch.pop('cell_index')
    drug_a_index = batch.pop('drug_a_index')
    drug_b_index = batch.pop('drug_b_index')
    batch['cell'] = cell_bank.index_select(0, cell_index)
    batch['smiles_a'] = smiles_bank.index_select(0, drug_a_index)
    batch['smiles_b'] = smiles_bank.index_select(0, drug_b_index)
    batch['fingerprint_a'] = fingerprint_bank.index_select(0, drug_a_index)
    batch['fingerprint_b'] = fingerprint_bank.index_select(0, drug_b_index)
    return batch


def evaluate(model, loader, device, cell_bank, smiles_bank, fingerprint_bank, criterion):
    model.eval()
    targets = []
    preds = []
    total_loss = 0.0
    count = 0
    amp_enabled = USE_AMP and device.type == 'cuda'
    with torch.inference_mode():
        for batch in loader:
            batch = prepare_batch(batch, device, cell_bank, smiles_bank, fingerprint_bank)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                out = model(batch)
            pred = out['regression']
            total_loss += float(criterion(pred, batch['y']).item()) * int(pred.shape[0])
            count += int(pred.shape[0])
            targets.extend(batch['y'].detach().cpu().numpy().tolist())
            preds.extend(pred.detach().float().cpu().numpy().tolist())
    metrics = regression_metrics(np.asarray(targets), np.asarray(preds))
    return metrics, total_loss / max(count, 1)


def build_experiment_data(split, seed, device_ids, device):
    data_dir = os.path.join(DATA_ROOT, split)
    train_csv = os.path.join(data_dir, 'train.csv')
    val_csv = os.path.join(data_dir, 'val.csv')
    test_csv = os.path.join(data_dir, 'test.csv')
    for path in (train_csv, val_csv, test_csv, GRAPH_NPY):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
    parallel_factor = max(1, len(device_ids))
    train_batch = MAX_TRAIN_BATCH_SIZE_PER_GPU
    eval_batch = MAX_EVAL_BATCH_SIZE_PER_GPU
    if device.type == 'cpu' or any(torch.cuda.get_device_properties(i).total_memory < 24 * 1024 ** 3 for i in device_ids):
        train_batch = min(train_batch, LOW_MEMORY_BATCH_SIZE)
        eval_batch = min(eval_batch, LOW_MEMORY_BATCH_SIZE)
    loaders = build_dataloaders(
        train_csv=train_csv,
        val_csv=val_csv,
        test_csv=test_csv,
        expression_path=EXPRESSION_CSV,
        mutation_path=MUTATION_CSV,
        cnv_path=CNV_CSV,
        graph_path=GRAPH_NPY,
        drug_id_path=DRUGID_NPY,
        smiles_feature_path=SMILES_FEATURE_CSV,
        fingerprint_path=FINGERPRINT_CSV,
        max_drug_nodes=None if AUTO_MAX_DRUG_NODES else MAX_DRUG_NODES,
        pin_memory=PIN_MEMORY,
        seed=seed,
        reference_batch_size=REFERENCE_BATCH_SIZE_PER_GPU * parallel_factor,
        max_train_batch_size=train_batch * parallel_factor,
        eval_budget_multiplier=EVAL_BUDGET_MULTIPLIER,
        max_eval_batch_size=eval_batch * parallel_factor,
        num_workers=NUM_WORKERS
    )
    train_loader, val_loader, test_loader, graph_store, cell_bank_cpu, aux_banks_cpu, aux_meta = loaders
    data = {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'graph_store': graph_store,
        'cell_bank': cell_bank_cpu.to(device),
        'smiles_bank': aux_banks_cpu['smiles'].to(device),
        'fingerprint_bank': aux_banks_cpu['fingerprint'].to(device),
        'aux_meta': aux_meta
    }
    return data


def create_model(graph_store, aux_meta, device, device_ids):
    model = MTCAFSyn(
        drug_node_dim=graph_store.node_dim,
        drug_edge_dim=graph_store.edge_dim,
        smiles_input_dim=aux_meta['smiles_feature_dim'],
        fingerprint_dim=aux_meta['fingerprint_dim'],
        hidden_dim=HIDDEN_DIM,
        max_drug_nodes=int(graph_store.max_nodes),
        cell_tokens=CELL_TOKENS,
        gine_layers=GINE_LAYERS,
        gine_mlp_expansion=GINE_MLP_EXPANSION,
        gine_dropout=GINE_DROPOUT,
        gine_train_eps=GINE_TRAIN_EPS,
        cell_transformer_heads=CELL_TRANSFORMER_HEADS,
        hidden_dropout=HIDDEN_DROPOUT,
        cnn_dropout=CNN_DROPOUT,
        tri_h_dim=TRI_H_DIM,
        tri_rank=TRI_RANK,
        tri_glimpse=TRI_GLIMPSE,
        tri_context_dim=TRI_CONTEXT_DIM,
        tri_dropout_cell=TRI_DROPOUT_CELL,
        tri_dropout_drug=TRI_DROPOUT_DRUG,
        tri_fusion_dropout=TRI_FUSION_DROPOUT,
        modality_fc_dim=MODALITY_FC_DIM,
        head_dropout=HEAD_DROPOUT,
        smiles_bottleneck_dim=SMILES_BOTTLENECK_DIM,
        fingerprint_bottleneck_dim=FINGERPRINT_BOTTLENECK_DIM,
        aux_dropout=AUX_FEATURE_DROPOUT,
        cell_adapter_kernel=CELL_ADAPTER_KERNEL,
        cell_adapter_dropout=CELL_ADAPTER_DROPOUT,
        pair_residual_dim=PAIR_RESIDUAL_DIM,
        pair_residual_dropout=PAIR_RESIDUAL_DROPOUT
    ).to(device)
    if len(device_ids) > 1:
        model = nn.DataParallel(model, device_ids=device_ids, output_device=device_ids[0])
    return model


def run_training(split, seed, device_ids, device):
    set_seed(seed)
    data = build_experiment_data(split, seed, device_ids, device)
    train_loader = data['train_loader']
    val_loader = data['val_loader']
    graph_store = data['graph_store']
    cell_bank = data['cell_bank']
    smiles_bank = data['smiles_bank']
    fingerprint_bank = data['fingerprint_bank']
    model = create_model(graph_store, data['aux_meta'], device, device_ids)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP and device.type == 'cuda')
    criterion = nn.MSELoss()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    best_path = os.path.join(OUTPUT_DIR, f'best_{split}_{seed}_reg.pt')
    best_value = float('inf')
    best_epoch = None
    no_improve = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_targets = []
        train_preds = []
        amp_enabled = USE_AMP and device.type == 'cuda'
        for batch in train_loader:
            batch = prepare_batch(batch, device, cell_bank, smiles_bank, fingerprint_bank)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                out = model(batch)
            pred = out['regression']
            loss = criterion(pred, batch['y'])
            train_targets.extend(batch['y'].detach().cpu().numpy().tolist())
            train_preds.extend(pred.detach().float().cpu().numpy().tolist())
            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        train_metrics = regression_metrics(np.asarray(train_targets), np.asarray(train_preds))
        val_metrics, _ = evaluate(
            model,
            val_loader,
            device,
            cell_bank,
            smiles_bank,
            fingerprint_bank,
            criterion
        )
        print(
            f"Split {split} | Seed {seed} | Epoch {epoch:03d} | "
            f"{format_regression_metrics('Train', train_metrics)} | "
            f"{format_regression_metrics('Val', val_metrics)}"
        )
        current_value = val_metrics['RMSE']
        if np.isfinite(current_value) and current_value < best_value:
            best_value = float(current_value)
            best_epoch = epoch
            no_improve = 0
            state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            torch.save(state, best_path)
            print(
                f"Split {split} | Seed {seed} | Best checkpoint saved | "
                f"Epoch {best_epoch:03d} | Val RMSE={best_value:.6f}"
            )
        else:
            no_improve += 1
        if no_improve >= EARLY_STOPPING_PATIENCE:
            break
    if best_epoch is None or not os.path.isfile(best_path):
        raise RuntimeError(f'Split {split}, seed {seed} 未能保存有效的最佳验证集模型。')
    del model, optimizer, train_loader, val_loader, data
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        'split': split,
        'seed': seed,
        'best_epoch': best_epoch,
        'best_path': best_path,
        'best_val_rmse': best_value
    }


def run_final_tests(split, trained_runs, device_ids, device):
    set_seed(SEEDS[0])
    data = build_experiment_data(split, SEEDS[0], device_ids, device)
    test_loader = data['test_loader']
    graph_store = data['graph_store']
    cell_bank = data['cell_bank']
    smiles_bank = data['smiles_bank']
    fingerprint_bank = data['fingerprint_bank']
    criterion = nn.MSELoss()
    for run in trained_runs:
        seed = run['seed']
        set_seed(seed)
        model = create_model(graph_store, data['aux_meta'], device, device_ids)
        state = torch.load(run['best_path'], map_location=device)
        target_model = model.module if isinstance(model, nn.DataParallel) else model
        target_model.load_state_dict(state)
        test_metrics, test_loss = evaluate(
            model,
            test_loader,
            device,
            cell_bank,
            smiles_bank,
            fingerprint_bank,
            criterion
        )
        result_path = os.path.join(OUTPUT_DIR, f"{split}{seed}_reg.csv")
        init_regression_results_csv(result_path)
        append_regression_test_result(result_path, run['best_epoch'], test_metrics)
        print(
            f"Final Test | Split {split} | Seed {seed} | "
            f"Best Epoch {run['best_epoch']:03d} | "
            f"Best Val RMSE={run['best_val_rmse']:.6f} | "
            f"{format_regression_metrics('Test', test_metrics)} | "
            f"Test Loss={test_loss:.6f}"
        )
        del model, target_model, state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    del test_loader, data
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass
        device_ids = GPU_IDS
        if not device_ids:
            raise RuntimeError('检测到 CUDA，但没有可用 GPU。')
        device = torch.device(f'cuda:{device_ids[0]}')
    else:
        device_ids = []
        device = torch.device('cpu')
    trained_runs = []
    for split in SPLITS:
        for seed in SEEDS:
            print(f'Start training | Split {split} | Seed {seed} | Task regression')
            trained_runs.append(run_training(split, seed, device_ids, device))
    for split in SPLITS:
        split_runs = [run for run in trained_runs if run['split'] == split]
        print(f'Start final testing | Split {split} | Models {len(split_runs)}')
        run_final_tests(split, split_runs, device_ids, device)


if __name__ == '__main__':
    main()
