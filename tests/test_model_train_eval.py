import numpy as np
import pandas as pd
from pathlib import Path
from phyx.config.config import load_config
from phyx.models.xgb_multioutput import train_model, save_model
from phyx.eval.metrics import evaluate_model

def _make_tiny(tmp_path: Path):
    cols = [f"Rrs_{w}" for w in range(400, 711, 10)]
    targets = ["dia","chl","cya","coc","din","pha","tot_chla"]
    n = 120
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, len(cols)))
    Y = X[:, :7] @ rng.normal(size=(7, len(targets))) + rng.normal(size=(n, len(targets)))
    df = pd.DataFrame(np.hstack([X,Y]), columns=cols+targets)
    train = tmp_path/"train.csv"; test = tmp_path/"test.csv"
    df.iloc[:100].to_csv(train, index=False); df.iloc[100:].to_csv(test, index=False)

    cfg_path = tmp_path/"cfg.yaml"
    cfg_path.write_text(f"""
paths:
  train_csv: {train.as_posix()}
  test_csv: {test.as_posix()}
  target_order: {targets}
bands: pace_like
cv: {{seed: 0, n_splits: 2, test_size: 0.2}}
xgb: {{n_estimators: 30, max_depth: 3, learning_rate: 0.1, subsample: 1.0, colsample_bytree: 1.0, gamma: 0.0, reg_lambda: 1.0, reg_alpha: 0.0, random_state: 0}}
optuna: {{enabled: false}}
""")
    return load_config(cfg_path)

def test_train_and_eval(tmp_path):
    cfg = _make_tiny(tmp_path)
    outdir = tmp_path/"artifacts"
    model, meta = train_model(cfg, outdir)
    assert "targets" in meta and "features" in meta
    save_model(model, outdir/"model.pkl")

    metrics = evaluate_model(cfg, outdir/"model.pkl", outdir)
    assert set(metrics) >= {"rmse_macro","mae_macro","r2_macro"}
