# Group13_Data_Analysis

Hi, this is HAMMOUTI Walid and FERKIOUI Akram, and this is our Part 1 mini-project.

## This branch

`data/01-load-check` is HAMMOUTI Walid's part: load the dataset and check it (Tasks 1-4). Nothing fancy yet, no cleaning.

Notebook: `notebooks/01_load_and_check.ipynb` — open it and **Run All**. It looks for `precision_agriculture_dataset.csv` in the folder above the repo, in `Data/`, or in `Data/raw/`.

At the end you get `Data/data_quality_report.csv`.

```bash
pip install -r requirements.txt
```

## What I found

15,000 rows, 32 columns. No missing values, no duplicates, no impossible values. Timestamps look clean: 2024-01-01 to 2024-11-08, in order, one every 30 minutes.

I used `environmental_condition` as the target for now — still to confirm with the instructor.

Branch `data/02-leakage-eda` (Tasks 5-7) is in `notebooks/02_leakage_and_exploration.ipynb`. Quick version: the irrigation columns just repeat Dry_Stress, so we remove them later. Classes are quite unbalanced (Optimal 42.6%, Heat_Stress only 4.0%).

Next: Tasks 8-9 (cleaning).
