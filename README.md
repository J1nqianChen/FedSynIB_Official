# FedSynIB Clean

This is a minimal release tree for the domain-shift federated learning code used by FedSynIB.

## Included

- Algorithms: `FedAvg`, `FedBN`, `Ditto`, `FDSE`, `FedSynIB`
- Datasets: Office-Caltech10, PACS, DomainNet-top10
- Model families: AlexNet-style backbone and DSE-AlexNet for FDSE
- One ready-to-run Office-Caltech10 FedSynIB config: `configs/office10_fedsynib.yaml`

Large raw dataset archives, historical experiment outputs, unrelated algorithms, analysis notebooks, and private launcher scripts are intentionally excluded.

## Install

```bash
pip install -r requirements.txt
```

`cvxopt` is required by FDSE for its quadratic program. If you do not run FDSE, it can be omitted.

## Prepare Office-Caltech10

Place/download the Office-Caltech10 raw data as required by `PFL/dataset/generate_office10.py`, then run:

```bash
python PFL/dataset/generate_office10.py \
  --root /path/to/OfficeCaltech10 \
  --out_dir PFL/dataset/fl_office10
```

The training config expects files such as:

```text
PFL/dataset/fl_office10/officecaltech_amazon_train_224.npy
PFL/dataset/fl_office10/officecaltech_amazon_val_224.npy
PFL/dataset/fl_office10/officecaltech_amazon_test_224.npy
```

## Run FedSynIB on Office-Caltech10

```bash
python PFL/system/main.py \
  --config configs/office10_fedsynib.yaml \
  --device cuda \
  --device-id 0
```

To run a baseline with the same config:

```bash
python PFL/system/main.py --config configs/office10_fedsynib.yaml --algorithm FedAvg
python PFL/system/main.py --config configs/office10_fedsynib.yaml --algorithm FedBN
python PFL/system/main.py --config configs/office10_fedsynib.yaml --algorithm Ditto
python PFL/system/main.py --config configs/office10_fedsynib.yaml --algorithm FDSE
```

For FDSE, the entry script automatically switches the model from `alexnet` to `dse-alexnet`.

## FedSynIB protocol

FedSynIB uses a two-phase client update.

1. Shared/invariant phase: train only the invariant branch on augmented views using classification, prototype alignment, and invariant KL-capacity loss.
2. Specific/local phase: freeze the shared branch, stop gradients through `Z_inv`, and train only the specific branch using original views and specific KL-capacity loss.

Only the shared-branch snapshot after phase 1 and class-wise latent statistics are uploaded. Specific branch parameters and local BN statistics remain client-local.
