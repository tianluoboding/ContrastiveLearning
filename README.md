# ContrastiveLearning (Repro Core)

This package contains the core code used to reproduce the two-stage contrastive-learning experiments and the AUC-probe early-stopping reruns.

## Included

- Core training scripts:
  - `scripts/sweep_embed_dim.py`
  - `scripts/sweep_diabetes_twostage.py`
  - `scripts/recompute_twostage_threshold.py`
  - `scripts/collect_all_metrics_threshold.py`
- Core library modules:
  - `src/training/trainer.py`
  - `src/data/{loader.py,diabetes_loader.py,triplets.py,pairs.py}`
  - `src/models/{encoder.py,losses.py}`
  - required `__init__.py` files

## Run examples

From project root:

```bash
python scripts/sweep_embed_dim.py \
  --loss_type binary \
  --embed_dim 32 \
  --device cuda \
  --sweep_root outputs/embed_dim_sweep_auc_rf \
  --early_stop_metric val_auc \
  --auc_probe rf
```

```bash
python scripts/sweep_diabetes_twostage.py \
  --device cuda \
  --output_dir outputs/diabetes_auc_logreg \
  --early_stop_metric val_auc \
  --auc_probe logreg
```

## Notes

- Data files are not included in this repository.
- Outputs (`models`, `results`, `logs`, `*.npy`) are intentionally excluded.
