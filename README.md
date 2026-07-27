# RI Predictor

A desktop application for predicting Retention Index (RI) using graph neural network (GNN) models.

## Features

- Load an input CSV file containing SMILES strings
- Configure SNP, SP, and SSNP model directories
- Preview input data before prediction
- Display prediction results in a table
- Runtime logging
- Append predictions to the input CSV and save

## Repository Structure

```
.
├── ri_gui.py              # Main GUI entry point
├── ri_predictor.py        # Core prediction logic used by the GUI
├── train.py               # Training pipeline (SSNP pre-training + SNP/SP transfer learning)
├── predict.py             # Standalone prediction script (single model or ensemble)
├── models.py              # AMGN + HGF model definitions
├── data_utils.py          # Chemical feature extraction and graph caching
├── train_utils.py         # Training, evaluation, and result saving helpers
├── SNP_model/             # SNP model weights (one fold)
├── SP_model/              # SP model weights (one fold)
├── SSNP_model/            # SSNP model weights
├── requirements.txt       # Python dependencies
└── ri_icon.ico            # Application icon
```

## Installation

```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Linux/macOS

pip install -r requirements.txt
```

## Run the GUI

```bash
python ri_gui.py
```

## Train Models

```bash
# Stage 1: pre-train the SSNP base model
python train.py --run_pretrain --dataset BOTH

# Stage 2/3: fine-tune on SNP and/or SP datasets
python train.py --dataset BOTH
```

Run `python train.py --help` to see all available options.

## Run Standalone Prediction

```bash
# Single model
python predict.py --input_csv input.csv --checkpoint SNP_model/snp_model_fold_1.pth

# Ensemble from a directory
python predict.py --input_csv input.csv --checkpoint_dir SNP_model
```

## Usage

1. Run `python ri_gui.py`.
2. Select an input CSV file that contains a `SMILES` column.
3. Choose an output CSV file path.
4. Select the corresponding model directories (auto-detected by default).
5. Click the prediction button and wait for the results.

## Dependencies

- Python 3.10+
- PyTorch
- PyTorch Geometric
- RDKit
- pandas / numpy
- scikit-learn
- matplotlib
- PyInstaller (optional, for building an executable)
