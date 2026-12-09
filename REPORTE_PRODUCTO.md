# Reporte del producto · Iathoncitos

**Integrantes:** Jhamil Brijan Peña Cárdenas, Tatiana Samira Ñahue Ticona, Oscar Céspedes
**Producto:** *Alerta Chacra* — https://jaed69.github.io/Iathoncitos/ (web instalable en el celular; en local: `python -m http.server -d docs`)
**Video pitch:** https://github.com/Jaed69/Iathoncitos/blob/main/pitch/alerta-chacra.mp4

---

## 1. ¿Qué modelo o arquitectura usaron?

Un ensamble de dos familias que se equivocan en cosas distintas. La **base lineal** es una regresión ridge multisalida (en forma dual) que lleva la ventana de 5 horas del GFS (t−2 a t+2, todas las celdas y variables) a cada píxel de 3 km. A eso se suma una regresión por píxel para la hora 00 UTC, cuando el WRF se reinicia desde el GFS, más una ridge sobre el campo completo del GFS que corrige el residuo de esa hora. Las **redes** son 14 U-Net condicionadas por la hora del día (FiLM); en 7 de ellas el encoder es una red pública preentrenada en ImageNet (ConvNeXt-nano y tiny, RegNetY-016, ResNet-26d, vía `timm`), que solas rinden menos pero se equivocan distinto y suman al promedio. Corrigen una base simple (climatología o regresión local por píxel) usando las ventanas de 5 y 9 horas del GFS, el relieve oficial (altura, pendientes, laplaciano, TPI, diferencia con la celda del GFS) y un mapa aprendido. Las recetas difieren en sus entradas (canales de viento, contexto de 24 h, base), no solo en la semilla, y se promedian sus pesos con EMA. La predicción final mezcla las redes y la base lineal con un peso por variable, y resta el sesgo medio de RH y T por hora medido en la validación de junio (reducido al 80 %).

La pérdida es la métrica oficial: la suma de √MSE de cada variable dividida entre su denominador fijo. La validación fue temporal y siempre hacia adelante, nunca aleatoria: se entrena con todo lo anterior a un corte y se valida en las semanas siguientes (cortes en mayo, el 1 de junio y el 16 de junio), solo en las horas que evalúa Kaggle.

| | |
|---|---|
| Arquitectura | Ridge sobre la ventana GFS (5 h) + OLS por píxel para las 00 UTC + residuo ridge a las 00 UTC + 14 U-Net con FiLM por hora (7 con encoder preentrenado de ImageNet), mezcla por variable + corrección por hora de RH y T |
| Parámetros / tamaño de los pesos | ~1,5 M por U-Net propia (7 redes, 10,6 M) y 13–31 M por red con encoder preentrenado (7 redes, 130 M) + ridge comprimido (SVD de rango 600); 368 MB en `models/` (ningún archivo pasa de 65 MB) |
| Score en el leaderboard público | 0,51456 |
| Score en tu validación local | 0,4116 en la segunda quincena de junio (entrenado hasta el 15 de junio), sección 3 del notebook |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | ~8 s para 28 horas en CPU (AMD Ryzen AI 7 350, 8 hilos), sin GPU |

## 2. ¿Para quién es y qué problema le resuelve?

Para las **familias agricultoras y ganaderas de altura** del Callejón de Huaylas y Conchucos, y para quienes les llevan la información: promotores comunitarios, oficinas municipales de gestión de riesgo y puestos de salud. CENEPRED ubica a unas **395 000 personas de Áncash en riesgo alto o muy alto de helada**, y a cerca de **102 000 productores** en distritos con riesgo para sus cultivos. Además, Áncash tuvo **396 incendios forestales en 2024**, casi todos originados en quemas de pastos que se escapan de control.

Hoy esa familia recibe, si acaso, un aviso de SENAMHI por departamento o provincia. El aviso no dice si la helada llegará a sus chacras de 3 800 m ni a qué hora. Con el producto sabe **qué noche y a qué hora empieza la helada en su franja de altitud y cuántas horas dura**, y puede regar en la tarde, cubrir almácigos o guardar las crías. También sabe **en qué horas una quema tiene más peligro de escaparse**: el mensaje dice "no queme" en las horas de peligro alto y señala las horas de menor riesgo si de todas formas va a quemar.

## 3. ¿Cuál es la propuesta de valor del producto?

Un aviso de helada y de quema **por caserío, por franja de altitud y por hora**, con la acción concreta a tomar, listo para reenviar por WhatsApp. En días que el modelo no vio, su pronóstico de temperatura nocturna se equivoca en promedio **0,85 °C** (el GFS, 3,55 °C). Detecta las heladas con **la mitad de falsas alarmas** que el GFS corregido por altura: 44 % contra 92 %, con una tasa de detección parecida (59 % contra 57 %).

## 4. ¿Por qué tu producto es diferente a algo usual?

Una app de clima muestra la temperatura de un punto, mientras que este producto dice **qué va a pasar y qué hacer** (avisos orientados al impacto). Separa además el fondo del valle de la puna, algo que el GFS a 27 km no ve. Tiene tres diferencias que no hemos encontrado juntas en otro servicio de la zona:

1. **Verificación pública.** La sección "¿Y acierta?" compara el modelo con el GFS en días que el modelo no vio. El usuario sabe cuánto confiar y la "confianza" de cada mensaje sale de ese error medido.
2. **Pensado para la última milla.** Son mensajes cortos, con una acción, en lenguaje simple y con un botón para compartir por WhatsApp, que es como llegan los avisos en el campo (el 95 % de los hogares de Áncash tiene celular). Lo retransmite el promotor de cada comunidad, el mecanismo con mejor evidencia para que la gente actúe según la investigación que revisamos. No usamos puntos ni rankings: la gamificación tiene efectos pequeños que se diluyen en semanas.
3. **Complementa a SENAMHI.** Cada mensaje remite a SENAMHI como fuente oficial. El producto baja su escala, no la reemplaza.

### La marca

- **Nombre.** *Alerta Chacra*: la chacra es la parcela de la familia, y a esa escala llega el aviso.
- **Historia.** El aviso de helada que llega al campo dice "Áncash" o "sierra central"; la helada cae en una ladera, a 3 800 m, a las dos de la mañana. El pronóstico global mide la cordillera con cuadros de 27 km, y para él el fondo del valle y la puna son el mismo lugar. Alerta Chacra cierra ese hueco entre el aviso y la chacra.
- **Logo.** Los dos picos son el Huascarán, la línea dorada es la chacra y el punto dorado es el aviso que llega a tiempo (`docs/assets/logo.svg`).
- **Voz.** De usted, frases cortas, primero la respuesta y después el dato: "Va a helar", "Riegue la chacra en la tarde". Sin tecnicismos en la pantalla principal; los números del modelo están en "¿Y acierta?".
- **Colores y letra.** Azul noche (#1B2140), papel (#F7F3EA) y dorado de ichu (#E9B13A); azules para la helada y del verde al rojo para la quema. Títulos en Fraunces y texto en Figtree.

### Cómo se usa

La primera pantalla responde una sola pregunta: **¿hiela esta noche en su chacra?** La persona elige su pueblo (o toca "Cerca de mí") y ve el veredicto, la mínima, la hora en que empieza a helar, cuántas horas dura, qué hacer y un botón para enviarlo por WhatsApp con el enlace de su pueblo. Debajo está el peligro de quema hora por hora y la temperatura de las próximas 48 horas. El sitio recuerda el pueblo, se instala en el celular como una app y guarda el último pronóstico para leerlo sin señal. Para el video hay una animación de 47 s hecha con HyperFrames en `pitch/alerta-chacra.mp4`.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **GFS.** `app/gfs_forecast.py` descarga de Open-Meteo el GFS de las próximas 48 horas, más 4 horas pasadas para la ventana del modelo. En modo repetición descarga el archivo histórico del mismo GFS.
2. **Modelo.** `app/forecast.py` carga los **mismos pesos de la submission** (`models/`, con `downscaling.ensemble.load`) y genera mapas horarios de 70×35 píxeles de humedad, temperatura y viento. El WRF con que se entrenó se reinicia a las 00 UTC y esa hora salta unos 5 °C respecto de sus vecinas; el producto la reemplaza por el promedio de las 23 y las 01 UTC para que la noche sea continua (`bridge_restart_hour`). La submission de Kaggle no lleva ese ajuste.
3. **Índices** (`app/indices.py`). Calcula la helada por niveles (≤ 2, 0, −2, −5 °C), el índice de Fosberg para quemas (temperatura, humedad y viento del modelo), la sensación térmica y el punto de rocío. Las reglas de aviso se calibraron en la validación de junio, porque el modelo suaviza los extremos: avisa helada desde +0,5 °C pronosticados.
4. **Lluvia, alrededor del modelo** (`app/rain.py`). El modelo no pronostica lluvia y el índice de Fosberg no la considera. El producto descarga de Open-Meteo la precipitación del mismo GFS, suma las 24 horas previas a cada hora y la interpola a los píxeles de 3 km. Con hasta 0,5 mm el índice no cambia; desde 5 mm se anula; entre ambos baja en línea recta. Esos dos límites son una decisión de diseño, no un ajuste con datos. El mensaje dice cuándo la lluvia bajó el peligro. Si Open-Meteo falla, el pronóstico se publica igual, sin esta corrección. Esta capa no toca el modelo ni la submission de Kaggle.
5. **Por pueblo** (`app/places.py`, `app/alerts.py`). Para 22 pueblos y 3 zonas de montaña resume cada noche (mínima, hora de inicio, horas de helada, probabilidad) en su píxel y en cada franja de 500 m de altitud a 10 km a la redonda. También resume cada día (peligro de quema, horas de menor riesgo). Los mensajes salen de plantillas fijas: ningún modelo de lenguaje redacta pronósticos.
6. **Publicación.** `app/build.py` escribe JSON en `docs/data/`. El sitio estático los dibuja sobre un mapa con Leaflet. Un workflow de GitHub Actions (`.github/workflows/forecast.yml`) repite todo cada 6 horas en CPU y publica en GitHub Pages, sin servidor de inferencia.

## 6. Limitaciones y próximos pasos

- **El modelo no pronostica lluvia.** El peligro de quema usa la lluvia del GFS a 27 km: un aguacero local puede no aparecer, y la regla de lluvia (0,5 y 5 mm en 24 horas) no está calibrada con incendios reales. **Suaviza los extremos:** en horas que helaron estaba +1,03 °C más caliente, por eso la regla de aviso está corrida 0,5 °C y aun así detecta el 59 % de las horas de helada. Cada píxel promedia 3 km: en hondonadas la helada es más fuerte, y en cumbres los valores no sirven (solo accesos y campamentos base).
- **La verificación** usa dos semanas de junio de 2024 contra el WRF, no contra estaciones. Las coordenadas de los pueblos son aproximadas.
- **En diciembre** (temporada de lluvias) el pronóstico en vivo casi no muestra heladas en zonas de cultivo. Por eso el sitio incluye repeticiones de la temporada seca de 2026, hechas con el mismo modelo y el GFS archivado de Open-Meteo.
- **Próximos pasos:**
  - Un bot de WhatsApp que envíe la alerta de la noche a las 17:00 y pregunte a la mañana siguiente "¿Heló anoche?", para medir el acierto con reportes reales.
  - Audios en quechua de Áncash grabados por hablantes nativos.
  - Verificación contra estaciones de SENAMHI.
  - Más pueblos, a partir del padrón de centros poblados de INEI.
  - Trabajar con las oficinas de riesgo de las municipalidades y con SENAMHI Huaraz.
