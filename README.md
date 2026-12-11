# PD gut microbiome classifiers — reference analysis code

Reference implementations for the manuscript analyses of nested genus + clinical
classifiers for Parkinson’s disease (PD), covering:

1. **DNN** — 15-feature feed-forward network  
2. **SHAP** — probability-scale feature attributions  
3. **KAN** — matched 15-input MultKAN for symbolic edge functions  
4. **Metrics** — AUROC / average precision, bootstrap CIs, equal-width calibration  

Scripts follow the Methods architecture and training settings. Paths are relative
to the repository root. Synthetic demo tables are included for local smoke tests;
public cohort pointers are given below (Qiita / ENA).

Manuscript DNN training used **Keras 2.2.4-tf** (TensorFlow backend) on the
AI FOR SCIENCE platform. Scripts here use a modern TensorFlow/Keras API with the
same architecture and training settings.

## Repository layout

```
configs/          Feature list + DNN/KAN settings (JSON)
src/              Reusable library code
scripts/          Command-line entry points
data/             Demo tables + data placement notes
outputs/          Runtime artefacts (ignored by git except .gitkeep)
```

## Quick start (demo)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Synthetic tables
python scripts/make_demo_data.py

# 2) DNN (use fewer epochs for a quick smoke test)
python scripts/train_dnn.py --epochs 50

# 3) SHAP on the trained DNN (cap rows for a quick smoke test)
python scripts/run_shap.py --n-explain 20 --skip-train-shap

# 4) Matched KAN (optional; needs pykan + torch)
# Default optimiser is LBFGS; use --opt Adam if OpenMP crashes on your host
python scripts/train_kan.py --steps 20 --opt LBFGS
# python scripts/train_kan.py --steps 20 --opt Adam

# 5) Metrics / calibration from prediction CSV
python scripts/evaluate_metrics.py \
  --predictions outputs/dnn/validation_predictions.csv
```

For a full DNN run matching Methods, omit `--epochs` (default **1000**) and keep
`--batch-size` / learning-rate settings from `configs/dnn_15feature.json`.

## Methods settings encoded here

**15-feature DNN** (`configs/dnn_15feature.json`)

- Hidden layers: 50 tanh → 50 tanh → 1 sigmoid  
- L2 kernel regularisation λ = 0.001  
- Adam, learning rate 0.01, batch size 1024, 1000 epochs  
- Inputs mean-centred with **training-set means only**

**Metrics** (`src/metrics.py`)

- AUROC and average precision  
- 2,000 bootstrap resamples; single-class draws skipped  
- Calibration: **10 equal-width probability bins** on [0, 1]

**KAN** (`configs/kan_15feature.json`)

- Width 15 → 1 → 1  
- L-BFGS, 100 steps, grid = 3, k = 3, λ = 0.001  
- Input normalisation disabled; logits → sigmoid for AUROC

## Public data

Cohort 16S / metadata:

- Qiita study 10567  
- ENA ERP016332  
- Hill-Burns et al., *Mov. Disord.* (2017)

See `data/README.md` for the expected table schema. Do not upload identifiable
participant IDs to a public fork.

## Privacy notes

- All I/O paths are resolved from the repository root (`src/paths.py`).  
- Metadata JSON stores **relative** paths only.  
- `.gitignore` excludes model weights, private data folders, and OS junk files.  
- Demo labels are simulated and used for pipeline testing.

## Citation

If you use these scripts, cite the accompanying manuscript and the original
NGRC microbiome resource (Hill-Burns et al., 2017).
