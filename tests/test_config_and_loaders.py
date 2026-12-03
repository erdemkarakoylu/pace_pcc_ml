from pathlib import Path
import pandas as pd
from phyx.config.config import load_config
from phyx.dataio.loaders import check_inputs, load_xy

def test_config_loads_defaults():
    cfg = load_config(Path("config/defaults.yaml"))
    assert cfg.paths.target_order and cfg.bands in {"pace_like","modis","viirs"}

def test_load_xy(tmp_path):
    # make tiny CSV
    cols = [f"Rrs_{w}" for w in range(400, 711, 10)]
    targets = ["dia","chl","cya","coc","din","pha","tot_chla"]
    df = pd.DataFrame([[0]*len(cols+targets)], columns=cols+targets)
    train = tmp_path/"train.csv"; test = tmp_path/"test.csv"
    df.to_csv(train, index=False); df.to_csv(test, index=False)

    # temp config
    cfg_path = tmp_path/"cfg.yaml"
    cfg_path.write_text(f"""
paths:
  train_csv: {train.as_posix()}
  test_csv: {test.as_posix()}
  target_order: {targets}
bands: pace_like
cv: {{seed: 0, n_splits: 2, test_size: 0.5}}
xgb: {{n_estimators: 10, max_depth: 3, learning_rate: 0.1, subsample: 1.0, colsample_bytree: 1.0, gamma: 0.0, reg_lambda: 1.0, reg_alpha: 0.0, random_state: 0}}
optuna: {{enabled: false}}
""")
    cfg = load_config(cfg_path)
    check_inputs(cfg)
    X, y = load_xy(cfg, "train")
    assert X.shape[1] > 0 and y.shape[1] == len(targets)
