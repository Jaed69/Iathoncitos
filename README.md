# Alerta Chacra · Iathoncitos

**Avisos de helada y de peligro de quema, caserío por caserío, para la Cordillera Blanca y Conchucos (Áncash).**
Hackathon IA PUCP 2026 · DSC PUCP × IA-PUCP.

**Producto en vivo: https://jaed69.github.io/Iathoncitos/**

El pronóstico global (GFS, 27 km) no distingue el fondo del valle de la puna. Nuestro modelo de downscaling, el mismo que enviamos a Kaggle, lo convierte en mapas de 3 km de temperatura, humedad y viento, hora por hora y 48 horas adelante. Con esos mapas, el producto avisa:

- **Helada:** qué noche, a qué hora empieza y cuántas horas dura en cada franja de altitud alrededor de cada pueblo, y qué hacer (regar en la tarde, cubrir almácigos, guardar las crías, abrigar a niños y mayores).
- **Quema:** qué tan fácil se escapa un fuego cada hora del día (índice de Fosberg), con "no queme" en las horas de peligro alto.

Cada aviso es un mensaje corto, listo para que el promotor de la comunidad o la municipalidad lo comparta por WhatsApp. Más detalle en [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md); la investigación de usuarios y productos existentes está en [`reports/Producto de impacto Cordillera Blanca.md`](reports/Producto%20de%20impacto%20Cordillera%20Blanca.md).

## Resultados

| | |
|---|---|
| Kaggle (leaderboard público) | **0,51456** (starter: 0,428) |
| Validación temporal local (cortes de junio) | 0,422 |
| Error de la temperatura de noche (días no vistos) | **0,85 °C** (GFS interpolado: 3,55 °C) |
| Avisos de helada (≤ 0 °C) | Detecta 59 % de las horas, con 44 % de falsas alarmas (GFS corregido por altura: 92 % de falsas alarmas) |
| Peligro de quema alto | Detecta 60 %, con 36 % de falsas alarmas (el GFS nunca llega a "alto") |
| Inferencia | ~8 s para 28 horas en CPU, sin GPU |

La verificación completa la genera `python -m app.verify` y se ve en la sección "¿Y acierta?" del sitio.

## Cómo funciona

```text
Open-Meteo GFS (17×13, 0.25°)                     app/gfs_forecast.py
        │  ventanas de 5 y 9 horas
        ▼
Modelo de downscaling (models/, el de Kaggle)     downscaling/ensemble.py
  ridge sobre la ventana GFS (más peso a los días recientes)
  + 14 U-Net con relieve (7 con encoder preentrenado público de ImageNet)
  + corrección por hora de RH y T
        │  mapas horarios 70×35 a 3 km: RH, T, U, V
        ▼
Índices: helada por niveles, Fosberg,             app/indices.py
sensación térmica, punto de rocío
        ▼
Resumen por pueblo y franja de altitud            app/places.py, app/alerts.py
        ▼
docs/data/*.json  →  sitio estático (Leaflet)     app/build.py, docs/
  cada 6 h con GitHub Actions → GitHub Pages      .github/workflows/forecast.yml
```

## Estructura

```text
├── README.md · REPORTE_PRODUCTO.md · requirements.txt
├── downscaling/              ← paquete del modelo (data, métrica, ridge, U-Net, ensamble)
├── train/
│   ├── submission_notebook.ipynb   ← de la data oficial al submission.csv final (ejecutado, con salidas)
│   ├── train_final.py              ← lo mismo como script
│   └── experiments/                ← experimentos de validación (e01–e12)
├── models/                   ← pesos finales (368 MB): linear.npz, 14 redes .pt, ensemble.json
├── app/                      ← producto: gfs_forecast, forecast, indices, places, alerts, verify, build
├── docs/                     ← sitio (web instalable) + docs/data/*.json (en vivo, repeticiones y verificación)
├── pitch/                    ← animación de 47 s para el video (HyperFrames): alerta-chacra.mp4
├── tests/                    ← pytest
├── scripts/                  ← setup.sh (entorno + data), build_notebook.py
└── reports/, research_notes/ ← investigación (modelo y producto)
```

## Reproducir

**1. Entorno y data** (necesitas tu token de Kaggle en `~/.kaggle/kaggle.json` o en `KAGGLE_API_TOKEN`; nunca lo subas al repo):

```bash
bash scripts/setup.sh          # crea .venv (Python 3.12), instala requirements.txt y baja la data a data/
source .venv/bin/activate
```

**2. Modelo y submission.** Ejecuta `train/submission_notebook.ipynb`: valida en la segunda quincena de junio, entrena con toda la data, guarda los pesos en `models/` y escribe `train/submission.csv`. Tarda unos 15 minutos en una GPU. También corre en Kaggle (con la data de la competencia y GPU T4) o desde la terminal, que escribe `submissions/submission.csv`:

```bash
python -m train.train_final
```

**3. Producto:**

```bash
python -m app.build                                   # pronóstico en vivo -> docs/data/live.json
python -m app.build --replay helada-agosto-2026 2026-08-10 2026-08-12 "Helada del 10 de agosto de 2026"
python -m app.verify                                  # verificación (entrena el ensamble hasta el 16 de junio; ~8 min con GPU)
python -m http.server 8765 -d docs                    # abre http://127.0.0.1:8765
```

Para publicarlo, en GitHub ve a *Settings → Pages → Source: GitHub Actions*. El workflow `forecast` actualiza el pronóstico cada 6 horas y no necesita secretos: Open-Meteo es gratis y sin clave.

**4. Tests:**

```bash
python -m pytest tests/
```

## Reglas que respetamos

- El modelo se entrena y predice **solo con la data oficial** de Kaggle y el relieve oficial: no usa modelos meteorológicos preentrenados ni ajusta nada con el X del test. La corrección por hora de humedad y temperatura se estima en la validación de junio, con la data de entrenamiento.
- El producto usa **los mismos pesos** de la submission final, alimentados con el GFS de Open-Meteo. Las repeticiones de la temporada seca usan el archivo histórico del mismo GFS, solo para el producto.
- Semillas fijas y rutas relativas. Entre dos corridas en GPU las predicciones difieren muy poco, porque las operaciones de GPU no son exactamente deterministas.

## Limitaciones

El modelo no pronostica lluvia: el producto toma la lluvia del GFS (Open-Meteo, 27 km) para bajar el peligro de quema cuando el pasto está húmedo, y un aguacero local puede no aparecer. El modelo suaviza los extremos, por eso los avisos de helada se activan desde +0,5 °C pronosticados (regla calibrada en la validación). Cada píxel promedia 3 km: no sirve para cumbres, y en hondonadas la helada puede ser más fuerte. No reemplaza los avisos oficiales de [SENAMHI](https://www.senamhi.gob.pe/).

## Equipo

Iathoncitos — Jhamil Brijan Peña Cárdenas, Tatiana Samira Ñahue Ticona, Oscar Céspedes.

Para sumarte al equipo: en Kaggle acepta la invitación al equipo **Iathoncitos** y las reglas de la competencia, crea tu propio token de API y corre `bash scripts/setup.sh`.
