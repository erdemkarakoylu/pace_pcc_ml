import numpy as np
import pandas as pd
from pathlib import Path

import pytest

from phyx.config.config import load_config
from phyx.dataio.loaders import check_inputs, load_xy
from phyx.models.xgb_multioutput import train_model, save_model
from phyx.eval.metrics import evaluate_model
from phyx.explain.shap_runner import run_shap

@pytest.mark.smoke
def test_end_to_end_functions(tmp_path: Path):
    """Tiny end-to-end on synthetic data using temp files (auto-cleaned)."""
    # ----- make tiny CSVs that match default band preset & targets -----
    rrs_cols = [f"Rrs_{w}" for w in range(400, 711, 10)]  # 400..710 step 10
    targets = ["dia","chl","cya","coc","din","pha","tot_chla"]
    n = 160
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, len(rrs_cols)))
    Y = X[:, :7] @ rng.normal(size=(7, len(targets))) + rng.normal(size=(n, len(targets)))
    df = pd.DataFrame(np.hstack([X, Y]), columns=rrs_cols + targets)

    train_csv = tmp_path / "train.csv"
    test_csv  = tmp_path / "test.csv"
    df.iloc[:140].to_csv(train_csv, index=False)
    df.iloc[140:].to_csv(test_csv, index=False)

    # ----- write a minimal config tuned for speed -----
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"""
        paths:
            train_csv: {train_csv.as_posix()}
            test_csv:  {test_csv.as_posix()}
            target_order: {targets}
        bands: pace_like
        cv: {{seed: 0, n_splits: 2, test_size: 0.2}}
        xgb: {{n_estimators: 30, max_depth: 3, learning_rate: 0.1,
            subsample: 1.0, colsample_bytree: 1.0, gamma: 0.0,
            reg_lambda: 1.0, reg_alpha: 0.0, random_state: 0}}
        optuna: {{enabled: false}}
        """)

    # ----- run the pipeline via library functions -----
    cfg = load_config(cfg_path)
    check_inputs(cfg)
    X_df, y_df = load_xy(cfg, "train")
    assert X_df.shape[0] == 140 and y_df.shape[1] == len(targets)

    outdir = tmp_path / "artifacts"
    model, meta = train_model(cfg, outdir)
    assert set(meta) >= {"targets","features","bands","rmse_valid"}

    model_path = outdir / "model.pkl"
    save_model(model, model_path)
    metrics = evaluate_model(cfg, model_path, outdir)
    assert set(metrics) >= {"rmse_macro","mae_macro","r2_macro"}

    shap_npz = run_shap(cfg, model_path, outdir, nsamples=30)
    assert shap_npz.exists()
