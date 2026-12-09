"""Train the final model on ALL official training data, save the weights and write the submission.

Run from the repository root: python -m train.train_final
Outputs: models/ (linear.npz, net_*.pt, ensemble.json) and submissions/submission.csv
"""
import os
import time

import numpy as np
import torch

from downscaling import data, ensemble, submit


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    d = data.load()
    t0 = time.time()
    art = ensemble.fit(d["Xtr"], d["Ytr"], d["ttr"], d["static"])
    ensemble.save(art, os.path.join(root, "models"))
    # Predict with the weights as stored on disk, so the submission matches what the product loads.
    pred = ensemble.predict(ensemble.load(os.path.join(root, "models")), d["Xte"], d["tte"], d["static"])
    os.makedirs(os.path.join(root, "submissions"), exist_ok=True)
    sub = submit.write_submission(pred, d["tte"], os.path.join(root, "submissions", "submission.csv"))
    print(f"done in {time.time() - t0:.0f}s", sub.shape)
    print(sub.describe().loc[["mean", "min", "max"]].round(2))


if __name__ == "__main__":
    main()
