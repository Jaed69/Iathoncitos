"""Write a Kaggle submission file from full test predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data


def write_submission(pred: np.ndarray, times, path: str) -> pd.DataFrame:
    """pred: (len(times), 70, 35, 4) in target units. Rows follow sample_submission.csv."""
    sample = pd.read_csv(data.find("sample_submission.csv"), usecols=["id"])
    pos = {k: i for i, k in enumerate(times)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).to_numpy()
    r, c = parts[1].astype(int).to_numpy(), parts[2].astype(int).to_numpy()
    pred = pred.copy()
    pred[..., 0] = np.clip(pred[..., 0], 0, 100)          # RH is bounded; clipping never hurts RMSE
    sub = pd.DataFrame({"id": sample["id"]})
    for k, v in enumerate(data.VARS):
        sub[v] = pred[ti, r, c, k].round(3)
    assert sub.notna().all().all() and len(sub) == len(sample)
    sub.to_csv(path, index=False)
    return sub
