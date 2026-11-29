# El modelo está calibrado; lo que falta es información, no ajuste

Investigación del 2026-11-29 sobre el ensamble actual (ridge + 8 U-Nets, 0.50175 en el leaderboard público, líder 0.52543). Se descompuso el modelo en sus partes, se midió cuánto error aporta cada una con las predicciones de validación ya cacheadas (pliegues `jun1` y `jun2`, horas puntuadas) y se buscó literatura nueva para cada parte.

La conclusión es incómoda pero útil. **El postproceso ya no tiene margen**: la amplitud de las predicciones es la óptima para RMSE, los pesos del ensamble están bien y cuatro correcciones a posteriori medidas hoy dan entre −0.028 y +0.0015. **El error que queda es coherente dentro de cada corrida diaria de WRF y vive en la escala grande**, sobre todo en el viento, que concentra el 62-67 % del puntaje perdido. Eso apunta a información que las cuatro variables de superficie no contienen, no a un defecto de ajuste. La literatura nueva casi no aporta ganancias medidas para un caso tan pequeño como este. El margen realista en validación local es de **+0.01 a +0.02**, repartido entre miembros estructuralmente distintos para el ensamble, contexto de la corrida completa y predictores de estabilidad para el viento. La brecha con el líder (0.023) es del tamaño del ruido de un leaderboard público de ~10 días.

## Dónde está el error

Cifras medidas con `cache/preds`, mezcla ridge + 8 redes con los pesos de `models/ensemble.json`.

| Medida (jun1 / jun2) | RH | T | U | V |
|---|---|---|---|---|
| Razón RMSE/climatología de la mezcla | 0.308 / 0.520 | 0.427 / 0.416 | 0.705 / 0.704 | 0.799 / 0.792 |
| Parte del puntaje perdido | 14 % / 21 % | 19 % / 17 % | 32 % / 29 % | 36 % / 33 % |
| Correlación de anomalías predicha-real | 0.95 / 0.87 | 0.91 / 0.92 | 0.71 / 0.71 | 0.60 / 0.61 |
| Desv. estándar predicha / real | 0.97 / 1.00 | 0.86 / 0.80 | 0.76 / 0.65 | 0.64 / 0.56 |
| Error en escala grande (bloques de 15 km), parte del MSE | 70 % / 73 % | 57 % / 60 % | 48 % / 51 % | 50 % / 54 % |
| Razón solo en escala grande | 0.26 / 0.48 | 0.35 / 0.35 | 0.61 / 0.63 | 0.74 / 0.75 |
| Razón solo en escala fina | 0.78 / 0.76 | 0.75 / 0.72 | 0.86 / 0.83 | 0.87 / 0.85 |
| Error medio del día por píxel, parte del MSE (piso si fuera independiente: 12.5 %) | 37 % / 52 % | 33 % / 35 % | 26 % / 28 % | 28 % / 33 % |
| Autocorrelación del error a 3 h / a 24 h (jun2) | 0.64 / 0.46 | 0.46 / 0.34 | 0.35 / 0.25 | 0.44 / 0.29 |
| Sesgo global, parte del MSE | 0.5 % / 13.9 % | 1.3 % / 5.9 % | ~0 | ~0 |

Lecturas:

1. **La hora 00 está resuelta** (razones 0.09-0.33). Todo el puntaje perdido está en las horas 03-21. La peor hora en términos absolutos es la tarde (18-21 UTC) para el viento; la menos predecible en términos relativos es la noche (03-12 UTC).
2. **La amplitud ya es la óptima.** Para RMSE, la desviación estándar predicha debe igualar la correlación por la real. En el viento se cumple casi exacto (0.71 frente a 0.65-0.76; 0.60 frente a 0.56-0.64). Reescalar hacia la climatología no puede ganar nada, y la medición lo confirma.
3. **El viento falla también en la escala grande** (razón 0.61-0.75 en bloques de 15 km). Más detalle de terreno no arregla eso: falta el estado de mesoescala (viento en altura, estabilidad) que las cuatro variables de superficie no traen.
4. **El error es de la corrida, no de la hora.** Entre el 26 % y el 52 % del MSE es un error que se mantiene todo el día en el mismo píxel, dos a cuatro veces el piso de 12.5 %. Cada corrida de WRF toma su propio rumbo desde las 00 UTC y la red, que solo ve ±2-4 horas, no lo sabe.
5. **El ensamble está saturado por falta de diversidad.** Los errores de dos semillas correlacionan 0.89-0.94, los de dos familias de red 0.83-0.93 y los del ridge con las redes 0.81-0.90. Promediar ocho redes baja el MSE solo un 6-14 % respecto de una. Más semillas no sirven; solo un miembro con errores distintos.
6. **La deriva de RH es de régimen, no una no linealidad.** En `jun2` el sesgo de RH (−3.3 puntos) vale 0.009 de puntaje, pero en `jun1` es −0.6. El error por nivel de humedad es regresión a la media normal. `jun2` fue una quincena más húmeda que `jun1`, y el modelo quedó seco.
7. **El test pide extrapolar el viento.** La velocidad media de GFS en el test es 2.91 m/s frente a 2.45-2.66 en los meses de entrenamiento, y el 11 % de los valores de RH de GFS están bajo 40 % frente al 6 % de junio.

## El modelo en sus partes

| Parte | Estado actual | Evidencia de hoy | Veredicto |
|---|---|---|---|
| Entradas GFS (ventana, 4 variables) | t-2..t+2 y t-4..t+4, anomalías por hora | Ventana de 9: +0.005 medido antes | Falta contexto de la corrida entera y predictores de estabilidad |
| Variable de humedad | RH directa | Punto de rocío y log de presión de vapor medidos hoy: mejoran `jun1` (0.340 → 0.324) y empeoran `jun2` (0.540 → 0.567-0.583) | **Descartado** |
| Base lineal (ridge + OLS hora 00) | Ridge agrupado, rango 600 | Techo confirmado en L4; la literatura reciente coincide en que lo lineal es difícil de superar con pocos datos | Mantener; no invertir más |
| Red (U-Net ~1 M parámetros) | Hora como embedding, mapa estático, EMA | Sin ablación publicada para casos de meses de datos | Probar FiLM por hora y 3 niveles: sirven sobre todo como miembros diversos |
| Pérdida | Σ RMSE_v / denominador oficial | Alineada con la métrica | Mantener |
| Deriva estacional | Base local por píxel que sigue el nivel de GFS | DRO/IRM no superan a ERM bien ajustado (Gulrajani y Lopez-Paz) y aquí solo hay ~4 "entornos" (meses) | No abrir esa línea; validar dejando un mes fuera |
| Ensamble | Pesos por variable fijados a mano | Pesos por variable y hora: −0.001 al transferir de `jun1` a `jun2` | Pesos correctos; falta diversidad |
| Postproceso | Recorte de RH a [0, 100] | Escala por variable: +0.0015; por variable y hora: +0.0008; sesgo por píxel y hora: −0.028 (−0.001 con contracción 0.5); atenuar la escala fina ×0.9: −0.002 | **Cerrado** |
| Selección | 3 pliegues, σ ≈ 0.02 | — | Añadir bootstrap pareado por días |

## Lo que la búsqueda encontró, y lo que no

Los cuatro barridos de literatura devolvieron poca evidencia con números para este régimen. La mayoría de las fuentes se leyó solo como resumen de búsqueda; se marca cuáles se leyeron completas.

- **Encogimiento óptimo.** Para una predicción con correlación ρ, el MSE mínimo se alcanza con desviación estándar igual a ρ ([Subich et al.](https://arxiv.org/html/2501.19374v2), derivación leída). Es justo la condición que nuestro ensamble ya cumple.
- **Corrida completa como eje.** Una U-Net 3D con el plazo de pronóstico como profundidad, entrenada como un solo modelo para todos los plazos, redujo el RMSE un 22-31 % en pronóstico subestacional ([Ryu et al., GMD 2026](https://gmd.copernicus.org/articles/19/27/2026/), leído). Es otra escala temporal; transfiere por analogía.
- **Condicionamiento temporal con FiLM.** Una ablación reporta que el aporte de FiLM viene de las entradas temporales ([EGUsphere 2026-4377](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-4377/egusphere-2026-4377.pdf), solo resumen).
- **Viento nocturno.** En una CNN sobre WRF en el sureste de Francia, las mayores ganancias fueron de noche con estratificación estable (MAE 1.02 → 0.69 m/s), pero con altura de capa límite, radiación y velocidad de fricción como entradas ([Dupuy et al. 2023](https://npg.copernicus.org/articles/30/553/2023/), leído). No las tenemos; hay que construir sustitutos con T y viento.
- **Gradiente térmico en la Cordillera Blanca.** Unos 6.5 °C/km en la estación húmeda y 8.5 °C/km en la seca, con un rango diurno del viento de valle casi tres veces mayor en la seca ([registro OSU](https://kb.osu.edu/items/41022a68-c869-5703-83a3-11f0b3030508), solo resumen). El gradiente aprendido de febrero a junio queda corto para julio.
- **Análogos frente a CNN** para viento a 10 m en terreno complejo: ninguno redujo el RMSE de forma significativa y los análogos necesitan años de registro ([Rozoff y Alessandrini 2022](https://www.mdpi.com/1996-1073/15/5/1718), solo resumen). Un kNN solo vale como miembro diverso.
- **Apilado no negativo.** La restricción de no negatividad actúa como contracción ([Chen, Klusowski y Tan 2023](https://arxiv.org/pdf/2309.09880)). Con pesos que ya no mejoran al refinarlos, cambiar el método de apilado no aporta.

**No se encontró** evidencia con números para: preentrenamiento con pseudo-pares o autoencoders enmascarados sobre WRF, C-Mixup o CutMix en rejillas, SAM, SWA o destilación en downscaling, cabezas EOF, transformaciones de RH, ni escritos de competencias de downscaling con pocos datos. Todo lo que se proponga en esas líneas es un experimento sin respaldo.

## Experimentos, en orden

Valor de cada mejora con los denominadores oficiales: 0.1 m/s en V = 0.012; 0.1 m/s en U = 0.009; 1 punto de RH = 0.010; 0.1 K en T = 0.012. Las ganancias esperadas son estimaciones propias, no mediciones.

| # | Experimento | Parte | Por qué | Ganancia local esperada | Costo |
|---|---|---|---|---|---|
| 1 | Bootstrap pareado por bloques de un día sobre la diferencia de puntaje entre dos modelos en los mismos pliegues; añadir un pliegue "dejar mayo fuera" | Selección | Con σ ≈ 0.02 hoy no se distingue una mejora de 0.005. Sin esto, los pasos siguientes no se pueden juzgar | 0 directa | Bajo |
| 2 | Contexto de la corrida: un vector por día (media, mínimo, máximo y rango diurno de cada variable de GFS por celda, comprimido a ~32 componentes) que condiciona la red con FiLM en todas las horas de ese día | Entradas + red | El 26-52 % del error es constante en el día. La versión lineal no ayudó (L4); la no lineal no se probó | 0 a +0.010 | Medio |
| 3 | Predictores de estabilidad para el viento: rango térmico de 24 h de GFS, índice de calma exp(−velocidad/3 m/s), insolación sobre la ladera cos(i) y su acumulado desde el amanecer, y el vector de drenaje calma × rango térmico × (−∇z) | Entradas | Viento = 62-67 % del puntaje perdido; de noche es donde más gana la literatura | +0.003 a +0.010 | Medio |
| 4 | Miembros distintos: red con FiLM y 3 niveles; LightGBM o ridge sobre 30-50 componentes EOF por variable; kNN en el espacio EOF de GFS. Aceptar un miembro solo si la correlación de su error con la mezcla es menor que 0.8 | Ensamble | Los errores actuales correlacionan 0.81-0.94 | +0.003 a +0.008 | Medio |
| 5 | Corrección de T por altura con gradiente por hora, Γ_h·Δz, sin atarlo a la climatología de febrero a junio | Entradas | El gradiente de la estación seca es ~2 °C/km mayor | 0 a +0.004 | Bajo |
| 6 | Envío de cobertura con más peso en las redes (ridge ×0.5) | Selección | En el leaderboard las redes superan al ridge (0.4796 frente a 0.4710), al revés que en los pliegues | Cobertura, no ganancia | Muy bajo |
| 7 | Preentrenamiento con pseudo-pares (WRF promediado por bloques, degradado con el residuo real GFS − WRF) y ajuste fino con pares reales | Datos | Única vía de "más datos" dentro de las reglas; sin ganancia medida en la literatura | 0 a +0.005, incierto | Alto |

Cerrado por medición de hoy, no repetir: transformaciones de humedad, escalado a posteriori por variable o por hora, pesos de mezcla por hora, corrección de sesgo por píxel y hora, atenuación de la escala fina, más semillas de las mismas redes. Siguen descartados los resultados negativos de L4, L5 y L10 del documento `odd/tasks/kaggle-model-improvement.md`.

## El viento con la data que tenemos: medición del techo

Dos pruebas adicionales, solo con la data oficial de entrenamiento.

**Prueba del techo.** Para cada hora puntuada se buscó el día con la ventana GFS más parecida (excluyendo los 5 días vecinos) y se comparó el residuo del ridge fuera de pliegue de ambos días. Si quedara una función no lineal de GFS por aprender, dos situaciones GFS parecidas tendrían residuos parecidos. La correlación entre esos residuos es **0.05 para U y 0.07 para V** en el cuartil de vecinos más cercanos, frente a 0.02 con un día al azar. El residuo del viento es casi independiente de lo que GFS muestra. Reserva: con ~120 días por hora, los vecinos más cercanos están a media distancia de la mediana (46-62 frente a 90), así que la prueba no descarta estructura muy local.

**Variables derivadas en el ridge** (razón RMSE/climatología, horas puntuadas sin la 00, media de U y V en los tres pliegues):

| Variante | U y V | Las 4 variables |
|---|---|---|
| Base (ventana t-2..t+2) | 0.8316 | 0.6662 |
| + mínimo, máximo y media del día de GFS | 0.8313 | 0.6669 |
| + velocidad, velocidad×U, velocidad×V | 0.8262 | 0.6669 |
| + T×viento, rango térmico diario, rango×viento, índice de calma | 0.8239 | 0.6692 |
| + todos los canales no lineales | **0.8232** | 0.6725 |
| Ridge separado por cuadrante del flujo GFS | 0.8346 | 0.7624 |
| Ventana de 13 horas (t-6..t+6) | 0.8339 | 0.6694 |

Los canales no lineales de viento mejoran U y V en los tres pliegues (−0.008 de razón, unos **+0.004 de puntaje** si se aplican solo a U y V), pero empeoran RH y T: hay que usarlos solo para los objetivos de viento. El contexto del día en forma lineal, la ventana más larga y el modelo por régimen de flujo no aportan. Esto rebaja la expectativa del experimento 2 de la tabla anterior.

## Resultado de la implementación (2026-11-29)

Se implementaron y validaron las mejoras en la rama `feat/model-wind-features`. Toda comparación es pareada: los dos modelos se puntúan sobre los mismos días remuestreados (bootstrap por bloques de un día), lo que permite distinguir diferencias de 0.001.

| Mejora | Resultado en la mezcla (jun1 / jun2) | Decisión |
|---|---|---|
| Bootstrap pareado por días | Resuelve ±0.001; dos semillas de la misma red difieren 0.003-0.005 | Adoptado como criterio |
| Ridge de viento (canales no lineales, solo U y V) | +0.0027 [+0.0016, +0.0036] / +0.0001 [−0.0005, +0.0006] | Adoptado |
| Red con canales de viento | +0.0023 / +0.0016, dentro del ruido de semilla | Adoptada como miembro distinto |
| Red con contexto del día | +0.0012 / +0.0027, dentro del ruido de semilla | Adoptada como miembro distinto |
| Red con ambas cosas a la vez | −0.0025 / −0.0020 | Descartada |
| Análogos (kNN sobre 40 componentes de GFS) | −0.0005 / −0.0069 | Descartado |
| LightGBM sobre componentes EOF | −0.0007 / −0.0038 | Descartado |
| Predictores de estabilidad y gradiente térmico por hora | Incluidos en los canales de viento (rango térmico, calma, T × viento) | Sin modelo aparte |

**Receta nueva frente a la enviada** (ajuste, guardado, carga y predicción completos): base lineal 0.3894 → 0.3943, redes 0.4045 → 0.4070, **ensamble 0.4161 → 0.4189**. Diferencia pareada: +0.0036 [+0.0023, +0.0048] en `jun1` y +0.0020 [−0.0003, +0.0044] en `jun2`. Es una mejora real pero pequeña, coherente con la prueba del techo: unos +0.003, no un salto.

## Más variables derivadas y deformaciones ligeras (2026-11-29)

**Variables nuevas calculadas del mismo GFS**, probadas en el ridge (razón media en tres pliegues; negativo es mejor).

| Grupo | Viento, sobre los 13 canales actuales (0.8235) | RH y T, sobre las 4 variables (0.5008) |
|---|---|---|
| Advección de T y de RH | −0.0027 | +0.0026 |
| Dirección del viento (seno, coseno) y velocidad² | −0.0029 | +0.0070 |
| Módulo del gradiente de T y RH, divergencia × velocidad | −0.0026 | +0.0015 |
| RH × viento, RH × T | −0.0015 | +0.0024 |
| Tendencia de 2 h × viento | −0.0009 | +0.0142 |
| Depresión del punto de rocío y presión de vapor | +0.0060 | +0.0022 |
| Todos los grupos juntos | −0.0046 | — |

Para el viento siguen sumando, con rendimiento decreciente: todos juntos valen unos +0.002 de puntaje en el ridge y menos de +0.001 en la mezcla. Para RH y T ninguna variable derivada ayuda: la relación con GFS ya es casi lineal.

**Deformaciones ligeras de la entrada de las redes** (comparación pareada dentro de la mezcla, jun1 / jun2):

| Deformación | Resultado | Lectura |
|---|---|---|
| Desplazamiento espacial de hasta 0.3 celdas de GFS | −0.0057 / −0.0038 | Perjudica: la posición exacta respecto del relieve es información |
| Corrimiento temporal de hasta 0.5 h | +0.0015 / +0.0020 | Único candidato; del tamaño del ruido entre semillas |
| Omisión de cuadros (20 %) | +0.0001 / −0.0001 | Sin efecto |
| Las tres juntas, 30 épocas | −0.0026 / +0.0011 | Sin ganancia |

**Aumentar los datos con pseudo-pares** (promediar WRF para fabricar un GFS falso) no es viable aquí: el dominio de WRF cubre solo el 31 % × 47 % de la rejilla de GFS, así que la entrada completa no se puede reconstruir desde los objetivos.

## Qué esperar

Si los experimentos 2 a 5 rinden en la mitad de sus rangos, la validación de junio pasaría de ~0.416 a ~0.43, que con la relación observada entre local y leaderboard equivale a ~0.515-0.52. Es alcanzar al grupo de cabeza (0.507-0.525), no una ventaja segura: el leaderboard público son ~10 días y el privado pesa el 70 %. La decisión que más protege el resultado final es la selección de los dos envíos con el criterio del experimento 1, no una técnica nueva.

Todas las cifras de este informe salen de `cache/preds` y de los datos oficiales; ninguna usa las entradas de test para ajustar nada. Los tres guiones de análisis (descomposición del error, transformaciones de humedad, humedad por nivel) no están en el repositorio.
