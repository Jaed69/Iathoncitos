"""Build train/submission_notebook.ipynb from the `downscaling` package.

The notebook is self-contained: it writes the package source with %%writefile cells, so it runs
on Kaggle or Colab with only the official competition data. The package is the single source of
truth; re-run this script after changing it, then execute the notebook to store its outputs:

    python scripts/build_notebook.py
    cd train && jupyter nbconvert --to notebook --execute --inplace submission_notebook.ipynb
"""
import os

import nbformat as nbf

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODULES = ["data", "linear", "features", "model", "pipeline", "pretrained", "ensemble", "submit"]

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md("""# Hackathon IA PUCP 2026 · Notebook de la submission final — equipo Iathoncitos

De la data oficial al `submission.csv` final, de principio a fin y **solo con la data oficial de Kaggle**.

**Modelo.** Un ensamble de dos familias que se equivocan en cosas distintas:

1. **Base lineal**: una regresión ridge que lleva la ventana completa del GFS (5 horas, todas las celdas) a cada píxel de 3 km, más una regresión por píxel para la hora 00 UTC (a esa hora el WRF se reinicia desde el GFS) y una regresión ridge sobre el campo completo del GFS que corrige el residuo de esa hora. El viento (U y V) sale de una segunda ridge que además recibe canales no lineales calculados del mismo GFS: velocidad, velocidad × viento, temperatura × viento, rango térmico de 24 h e índice de calma. Las dos ridges dan más peso a los días recientes (peso exp(−edad / 40 días)), porque el test (julio) sigue la deriva hacia la estación seca.
2. **Redes U-Net** (14, con ventanas de 5 y 9 horas) que corrigen una base simple usando el relieve y la hora del día. No son solo semillas distintas: algunas reciben los canales de viento y otra el mínimo, máximo y media de las 24 h alrededor, porque redes con entradas distintas se equivocan en cosas distintas. Siete usan como encoder una red preentrenada pública de ImageNet (ConvNeXt-nano y tiny, RegNetY-016 y ResNet-26d, vía `timm`): solas rinden menos, pero sus errores se parecen menos a los del resto y por eso suman al promedio.

La predicción final promedia las redes y las mezcla con la base lineal, con un peso por variable.

**Cómo correrlo**
- **Kaggle:** agrega la data de la competencia `hackathon-ia-pucp-2026` y activa *GPU T4* (unos 40 minutos).
- **Local:** desde la carpeta `train/` del repositorio, con la data en `data/`.

Semillas fijas y rutas relativas. Entre dos corridas en GPU las predicciones difieren muy poco (las operaciones de GPU no son exactamente deterministas)."""),
         md("## 1. Código del modelo\n\nEstas celdas escriben el paquete `downscaling/` (el mismo código que usa el producto en `app/`)."),
         code("import os\nos.makedirs('downscaling', exist_ok=True)\nopen('downscaling/__init__.py', 'w').close()")]
for m in MODULES:
    src = open(os.path.join(ROOT, "downscaling", f"{m}.py")).read()
    cells.append(code(f"%%writefile downscaling/{m}.py\n{src}"))

cells += [
    md("## 2. Data"),
    code("""import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from downscaling import data, ensemble, submit

torch.manual_seed(0); np.random.seed(0)
print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no')
d = data.load()
X, Y, t, static = d['Xtr'], d['Ytr'], d['ttr'], d['static']
print('train X', X.shape, 'Y', Y.shape, t[0], '->', t[-1])
print('test  X', d['Xte'].shape, d['tte'][0], '->', d['tte'][-1])"""),
    md("""## 3. Validación temporal

Nunca un split aleatorio: se entrena con todo lo anterior al 16 de junio y se valida con las últimas dos semanas de junio, solo en las horas que evalúa Kaggle (00, 03, …, 21 UTC). La métrica es la oficial: 1 menos el promedio del RMSE de cada variable dividido entre el RMSE de la climatología.

Esta validación también mide una corrección: la relación entre el GFS y el WRF cambia hacia la estación seca, y un modelo entrenado con los meses anteriores sale algo seco y algo caliente en las semanas siguientes (sobre todo al amanecer, 12 UTC, que en junio y julio llega más tarde). El sesgo medio de RH y de T por hora en estas dos semanas, reducido al 80 %, se resta en la predicción final. Solo usa la data de entrenamiento."""),
    code("""VALIDATE = True      # pon False para saltar la validación y solo entrenar el modelo final
if VALIDATE:
    name, fit, val = data.folds(t)[-1]
    t0 = time.time()
    art = ensemble.fit(X[fit], Y[fit], t[fit], static, log=lambda m: None)
    blend, ridge, nets = ensemble.predict(art, X[val], t[val], static, parts=True)
    nets[data.hour(t[val]) == 0] = ridge[data.hour(t[val]) == 0]
    clim = data.climatology(Y[fit], t[fit])
    rows = []
    offset = ensemble.hour_offset(blend, Y[val], t[val])     # sesgo de RH y T por hora, medido hacia adelante
    fixed = blend + offset[data.hour(t[val])][:, None, None, :]
    for label, p in [('climatología', clim[data.hour(t[val])]), ('base lineal', ridge), ('redes', nets), ('ensamble', blend), ('ensamble + corrección', fixed)]:
        s, num, den = data.score(p, Y[val], t[val], clim)
        rows.append({'modelo': label, 'score': round(s, 4), **{f'RMSE {v}': round(float(r), 3) for v, r in zip(data.VARS, num)}})
    print(f'fold {name}: {fit.sum()} horas de entrenamiento, {val.sum()} de validación ({time.time() - t0:.0f} s)')
    display(pd.DataFrame(rows))
    print('corrección por hora UTC (cada 3 h) · RH (%):', offset[::3, 0].round(2), '· T (K):', offset[::3, 1].round(2))
else:
    offset = None"""),
    md("## 4. Modelo final\n\nSe entrena con **toda** la data de entrenamiento y se guardan solo los pesos."),
    code("""torch.manual_seed(0); np.random.seed(0)
t0 = time.time()
final = ensemble.fit(X, Y, t, static)
final['offset'] = offset          # corrección de la sección 3 (None si se saltó la validación)
MODELS = '../models' if os.path.isdir('../models') else 'models'
ensemble.save(final, MODELS)
size = sum(os.path.getsize(os.path.join(MODELS, f)) for f in os.listdir(MODELS) if f.endswith(('.pt', '.npz', '.json')))
print(f'entrenado en {time.time() - t0:.0f} s · pesos en {MODELS}/ ({size / 1e6:.0f} MB)')"""),
    md("## 5. Submission\n\nSe predice con los pesos tal como quedaron en disco, que son los mismos que carga el producto."),
    code("""model = ensemble.load(MODELS)
pred = ensemble.predict(model, d['Xte'], d['tte'])
sub = submit.write_submission(pred, d['tte'], 'submission.csv')
print(sub.shape)
sub.head()"""),
    md("## 6. Un ejemplo\n\nTemperatura del GFS (27 km), predicción del modelo (3 km) y relieve, para una hora del test."),
    code("""i = int(np.where(d['tte'] == '2024071518')[0][0])          # 15 de julio, 13:00 hora de Perú
gfs = data.interp(d['Xte'][i:i + 1], static)[0]
fig, ax = plt.subplots(1, 3, figsize=(12, 5))
for a, img, title, cmap in [(ax[0], gfs[..., 1] - 273.15, 'GFS interpolado · T (°C)', 'coolwarm'),
                            (ax[1], pred[i, ..., 1] - 273.15, 'Predicción 3 km · T (°C)', 'coolwarm'),
                            (ax[2], static['dem'], 'Relieve (m)', 'terrain')]:
    im = a.imshow(img, origin='lower', cmap=cmap); a.set_title(title); plt.colorbar(im, ax=a, shrink=0.7)
plt.tight_layout(); plt.show()"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
out = os.path.join(ROOT, "train", "submission_notebook.ipynb")
nbf.write(nb, out)
print("written", out, f"({len(cells)} cells)")
