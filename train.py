import os
import warnings

import torch
import torch.nn as nn

from dataloader import build_dataloaders
from model import MTCAFSyn
from utils import (
    append_regression_test_result,
    format_regression_metrics,
    init_regression_results_csv,
    move_batch_to_device,
    regression_metrics,
    set_seed,
)

warnings.filterwarnings("ignore")

DATA_ROOT = "../data/Drugcomb"
SPLIT_ROOT = os.path.join(DATA_ROOT, "random")
TRAIN_CSV = os.path.join(SPLIT_ROOT, "train.csv")
VAL_CSV = os.path.join(SPLIT_ROOT, "val.csv")
TEST_CSV = os.path.join(SPLIT_ROOT, "test.csv")
EXPRESSION_CSV = os.path.join(DATA_ROOT, "expression.csv")
CNV_CSV = os.path.join(DATA_ROOT, "CNV.csv")
MUTATION_CSV = os.path.join(DATA_ROOT, "mutation.csv")
DRUGID_NPY = os.path.join(DATA_ROOT, "Drugid.npy")
SMILES_FEATURE_CSV = os.path.join(DATA_ROOT, "SMILES.csv")
FINGERPRINT_CSV = os.path.join(DATA_ROOT, "fingerprint.csv")
GRAPH_NPY = os.path.join(DATA_ROOT, "graph.npy")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "results")
REGRESSION_RESULT_CSV = os.path.join(OUTPUT_DIR, "reg.csv")
BEST_WEIGHT = os.path.join(OUTPUT_DIR, "bestmodel.pt")

SEED = 42
GPU_ID = 0
REFERENCE_BATCH_SIZE = 32
MAX_TRAIN_BATCH_SIZE = 32
MAX_EVAL_BATCH_SIZE = 64
EVAL_BUDGET_MULTIPLIER = 2.0
EFFECTIVE_BATCH_SIZE = 128
DETERMINISTIC = False
NUM_WORKERS = 0
PIN_MEMORY = torch.cuda.is_available()
NON_BLOCKING_TRANSFER = True
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.0
MAX_EPOCHS = 500
EARLY_STOPPING_PATIENCE = 25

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
CELL_ADAPTER_KERNEL = 3
CELL_ADAPTER_DROPOUT = 0.1
PAIR_RESIDUAL_DIM = 256
PAIR_RESIDUAL_DROPOUT = 0.1
SMILES_BOTTLENECK_DIM = 256
FINGERPRINT_BOTTLENECK_DIM = 512
AUX_FEATURE_DROPOUT = 0.2


def _get_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if not 0 <= GPU_ID < torch.cuda.device_count():
        raise ValueError(f"GPU_ID={GPU_ID} 不存在，检测到 {torch.cuda.device_count()} 张 GPU。")
    return torch.device(f"cuda:{GPU_ID}")


def _prepare_batch(batch, device, cell_bank, smiles_bank, fingerprint_bank):
    batch = move_batch_to_device(
        batch,
        device,
        non_blocking=bool(NON_BLOCKING_TRANSFER and device.type == "cuda"),
    )
    cell_index = batch.pop("cell_index")
    drug_a_index = batch.pop("drug_a_index")
    drug_b_index = batch.pop("drug_b_index")
    batch["cell"] = cell_bank.index_select(0, cell_index)
    batch["smiles_a"] = smiles_bank.index_select(0, drug_a_index)
    batch["smiles_b"] = smiles_bank.index_select(0, drug_b_index)
    batch["fingerprint_a"] = fingerprint_bank.index_select(0, drug_a_index)
    batch["fingerprint_b"] = fingerprint_bank.index_select(0, drug_b_index)
    return batch


def _metrics_from_buffers(y_true, y_pred):
    return regression_metrics(
        y_true.detach().float().cpu().numpy(),
        y_pred.detach().float().cpu().numpy(),
    )


@torch.inference_mode()
def evaluate(model, loader, device, cell_bank, smiles_bank, fingerprint_bank):
    model.eval()
    total = len(loader.dataset)
    y_true_buf = torch.empty(total, dtype=torch.float32, device=device)
    y_pred_buf = torch.empty(total, dtype=torch.float32, device=device)
    offset = 0
    for batch in loader:
        batch = _prepare_batch(batch, device, cell_bank, smiles_bank, fingerprint_bank)
        reg_pred = model(batch)["regression"]
        bs = int(reg_pred.shape[0])
        end = offset + bs
        y_true_buf[offset:end].copy_(batch["y"], non_blocking=True)
        y_pred_buf[offset:end].copy_(reg_pred.float(), non_blocking=True)
        offset = end
    if offset != total:
        raise RuntimeError(f"评估样本计数异常：得到 {offset}，预期 {total}。")
    return _metrics_from_buffers(y_true_buf, y_pred_buf)


def _normalized_optimizer_step(model, optimizer, accumulated_samples):
    if accumulated_samples <= 0:
        return
    scale = 1.0 / float(accumulated_samples)
    for p in model.parameters():
        if p.grad is not None:
            p.grad.mul_(scale)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def train_one_epoch(
    model,
    loader,
    optimizer,
    regression_criterion,
    device,
    cell_bank,
    smiles_bank,
    fingerprint_bank,
    epoch,
):
    model.train()
    sampler = getattr(loader, "batch_sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch - 1)
    total = len(loader.dataset)
    y_true_buf = torch.empty(total, dtype=torch.float32, device=device)
    y_pred_buf = torch.empty(total, dtype=torch.float32, device=device)
    offset = 0
    accumulated_samples = 0
    optimizer.zero_grad(set_to_none=True)
    for batch in loader:
        batch = _prepare_batch(batch, device, cell_bank, smiles_bank, fingerprint_bank)
        reg_pred = model(batch)["regression"]
        loss = regression_criterion(reg_pred, batch["y"])
        loss.backward()
        bs = int(reg_pred.shape[0])
        end = offset + bs
        y_true_buf[offset:end].copy_(batch["y"].detach(), non_blocking=True)
        y_pred_buf[offset:end].copy_(reg_pred.detach().float(), non_blocking=True)
        offset = end
        accumulated_samples += bs
        if accumulated_samples >= EFFECTIVE_BATCH_SIZE:
            _normalized_optimizer_step(model, optimizer, accumulated_samples)
            accumulated_samples = 0
    if accumulated_samples:
        _normalized_optimizer_step(model, optimizer, accumulated_samples)
    if offset != total:
        raise RuntimeError(f"训练样本计数异常：得到 {offset}，预期 {total}。")
    return _metrics_from_buffers(y_true_buf, y_pred_buf)


def _to_device_bank(tensor, device):
    if device.type == "cuda" and PIN_MEMORY:
        try:
            tensor = tensor.pin_memory()
        except RuntimeError:
            pass
    return tensor.to(
        device,
        non_blocking=bool(NON_BLOCKING_TRANSFER and device.type == "cuda"),
    )


def main():
    set_seed(SEED, deterministic=DETERMINISTIC)
    device = _get_device()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = not DETERMINISTIC
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if not os.path.isfile(GRAPH_NPY):
        raise FileNotFoundError(
            f"找不到预先生成的分子图文件：{GRAPH_NPY}。"
            "请先运行 5.生成分子图特征.py 生成 ../data/Drugcomb/graph1.npy。"
        )
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    init_regression_results_csv(REGRESSION_RESULT_CSV)
    if os.path.isfile(BEST_WEIGHT):
        os.remove(BEST_WEIGHT)
    (
        train_loader,
        val_loader,
        test_loader,
        graph_store,
        cell_bank_cpu,
        aux_banks_cpu,
        aux_meta,
    ) = build_dataloaders(
        train_csv=TRAIN_CSV,
        val_csv=VAL_CSV,
        test_csv=TEST_CSV,
        expression_path=EXPRESSION_CSV,
        mutation_path=MUTATION_CSV,
        cnv_path=CNV_CSV,
        graph_path=GRAPH_NPY,
        drug_id_path=DRUGID_NPY,
        smiles_feature_path=SMILES_FEATURE_CSV,
        fingerprint_path=FINGERPRINT_CSV,
        max_drug_nodes=None if AUTO_MAX_DRUG_NODES else MAX_DRUG_NODES,
        pin_memory=PIN_MEMORY,
        seed=SEED,
        reference_batch_size=REFERENCE_BATCH_SIZE,
        max_train_batch_size=MAX_TRAIN_BATCH_SIZE,
        eval_budget_multiplier=EVAL_BUDGET_MULTIPLIER,
        max_eval_batch_size=MAX_EVAL_BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )
    cell_bank = _to_device_bank(cell_bank_cpu, device)
    smiles_bank = _to_device_bank(aux_banks_cpu["smiles"], device)
    fingerprint_bank = _to_device_bank(aux_banks_cpu["fingerprint"], device)
    del cell_bank_cpu, aux_banks_cpu
    model = MTCAFSyn(
        drug_node_dim=graph_store.node_dim,
        drug_edge_dim=graph_store.edge_dim,
        smiles_input_dim=aux_meta["smiles_feature_dim"],
        fingerprint_dim=aux_meta["fingerprint_dim"],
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
        pair_residual_dropout=PAIR_RESIDUAL_DROPOUT,
    ).to(device)
    regression_criterion = nn.MSELoss(reduction="sum")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    best_val_rmse = float("inf")
    epochs_without_improvement = 0
    print(f"Device: {device} | Task: Regression", flush=True)
    for epoch in range(1, MAX_EPOCHS + 1):
        train_reg = train_one_epoch(
            model,
            train_loader,
            optimizer,
            regression_criterion,
            device,
            cell_bank,
            smiles_bank,
            fingerprint_bank,
            epoch,
        )
        val_reg = evaluate(
            model, val_loader, device, cell_bank, smiles_bank, fingerprint_bank
        )
        print(
            f"Epoch {epoch:03d} | "
            f"{format_regression_metrics('Train', train_reg)} | "
            f"{format_regression_metrics('Val', val_reg)}",
            flush=True,
        )
        if val_reg["RMSE"] < best_val_rmse:
            best_val_rmse = val_reg["RMSE"]
            epochs_without_improvement = 0
            torch.save(model.state_dict(), BEST_WEIGHT)
            test_reg = evaluate(
                model, test_loader, device, cell_bank, smiles_bank, fingerprint_bank
            )
            append_regression_test_result(REGRESSION_RESULT_CSV, epoch, test_reg)
            print(
                f"Epoch {epoch:03d} | BEST UPDATED | "
                f"{format_regression_metrics('Test', test_reg)}",
                flush=True,
            )
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping at epoch {epoch}.", flush=True)
            break


if __name__ == "__main__":
    main()
