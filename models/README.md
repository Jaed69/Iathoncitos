# models/

Weights of the final model of team Iathoncitos: the ones that generate the Kaggle submission
and the ones the product loads. Written by `train/submission_notebook.ipynb`
(or `python -m train.train_final`); weights only, no optimiser state.

| File | Content |
|---|---|
| `linear.npz` | Linear base: ridge on the 5-hour GFS window (stored as a rank-600 SVD), the wind ridge for U and V on the same window with nonlinear wind channels (rank-300 SVD), per-pixel regressions (hour 00 and local base), hourly climatology, grid and relief |
| `net_local5_s0.pt`, `net_local9_s*.pt` | U-Nets that correct the local base, 5- and 9-hour windows |
| `net_local5wf_s1.pt`, `net_local5day_s2.pt` | The 5-hour net with the nonlinear wind channels, and with the minimum, maximum and mean of the surrounding 24 h |
| `net_clim9_s0.pt`, `net_clim9wf_s1.pt` | U-Nets that correct the hourly climatology, 9-hour window, without and with the wind channels |
| `net_cnx9_s*.pt`, `net_cnx9wf_s0.pt`, `net_cnxt9_s0.pt`, `net_reg9_s*.pt`, `net_r26d9_s0.pt` | Nets on the local base whose encoder is a public ImageNet-pretrained backbone from `timm` (ConvNeXt-nano, the same with the wind channels, ConvNeXt-tiny, RegNetY-016, ResNet-26d), fine-tuned; loading them needs `timm` but no download |
| `offset.json` | Per-hour additive correction of RH and T |
| `ensemble.json` | Members, their configuration and the blend weights |

Load and predict:

```python
from downscaling import ensemble
model = ensemble.load("models")
Y = ensemble.predict(model, X, times)   # X: (hours, 17, 13, 4) GFS, times: 'YYYYMMDDHH' UTC -> (hours, 70, 35, 4)
```
