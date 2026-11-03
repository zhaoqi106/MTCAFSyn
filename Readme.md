# Drug Sensitivity-Guided Multimodal Trilinear Contextual Attention Fusion for Predicting Synergistic Drug Combinations

## Overview

![Figure1](D:\slf\硕士\论文材料\第4篇论文材料\图\终版图\Figure1.png)

## Repository Structure

```text
MTCAFSyn/
├── data/
│   └── Drugcomb/
│       ├── Dataset.csv
│       ├── drug_smiles.csv
│       ├── Drugid.npy
│       ├── SMILES.csv
│       ├── fingerprint.csv
│       ├── graph.npy
│       ├── expression.csv
│       ├── mutation.csv
│       ├── CNV.csv
│       ├── random/
│       │   ├── train.csv
│       │   ├── val.csv
│       │   └── test.csv
├── code/
│   ├── model.py
│   ├── dataloader.py
│   ├── utils.py
│   ├── train.py
│   └── results/ 
```

---

## Files

### Source Code

| File | Description |
| --- | --- |
| `model.py` | MTCAFSyn network and its component modules. |
| `dataloader.py` | Loads molecular graphs, drug features, cell-line features, and dataset splits. |
| `utils.py` | Random seed, evaluation metrics, device utilities, and result saving. |
| `train.py`      | Training, validation, and testing.                           |

### Data Files

| File | Description |
| --- | --- |
| `Dataset.csv` | Original drug-combination sample table used for data splitting. |
| `drug_smiles.csv` | Drug IDs, drug names, and SMILES used to generate molecular graphs. |
| `Drugid.npy` | Drug ID mapping for molecular graph lookup. |
| `SMILES.csv` | Precomputed SMILES feature vectors (not raw SMILES strings). |
| `fingerprint.csv` | Binary molecular fingerprint features. |
| `graph.npy` | Precomputed PyTorch Geometric molecular graph objects. |
| `expression.csv` | Cell-line gene expression features. |
| `mutation.csv` | Cell-line gene mutation features. |
| `CNV.csv` | Cell-line copy number variation features. |
| `random/{train,val,test}.csv` | Training, validation, and test samples. |

---

## Environment Setup

### Requirements

```text
Python 3.10 (recommended)
PyTorch
PyTorch Geometric
RDKit
NumPy
pandas
scikit-learn
```

### Installation

```bash
conda create -n mtcafsyn python=3.10 -y
conda activate mtcafsyn

# Install the appropriate PyTorch version for your system/CUDA setup.
pip install torch
pip install -r requirements.txt
```

