# Data

## Demo tables (included after running `make_demo_data.py`)

| File | Description |
|---|---|
| `demo/train_15feature.csv` | Synthetic training table (default n = 227) |
| `demo/validation_15feature.csv` | Synthetic validation table (default n = 98) |

These files use the manuscript **15-feature column names** for local smoke tests. They are synthetic and are not the NGRC / Qiita cohort.

## Using the public cohort

Public stool 16S profiles and metadata are available from:

- Qiita study **10567**
- ENA accession **ERP016332**
- Primary cohort paper: Hill-Burns et al., *Movement Disorders* (2017)

Place processed tables in this folder (or pass explicit paths to the scripts), with columns matching `configs/features_15.json` plus a binary label column `y` (1 = PD, 0 = control).

Do **not** commit identifiable participant IDs or private clinical extracts to a public repository.

## Expected columns (15-feature panel)

```
g__Lactobacillus, age, g__Akkermansia, bmi,
g__Phascolarctobacterium, g__Butyricimonas, g__Porphyromonas,
g__Megasphaera, g__Roseburia, g__rc4-4, g__Bilophila,
g__Finegoldia, g__WAL_1855D, g__Anaerostipes, g__Odoribacter, y
```

Genus abundances should already be transformed as `log2(x + 1)` if following the manuscript preprocessing.
