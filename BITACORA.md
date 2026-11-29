# Bitácora de decisiones y contribuciones

## Contribuciones

El trabajo se hizo en conjunto. Los dos participamos en todas las partes, discutimos juntos cada decisión de modelado y revisamos los resultados y el reporte.

| Integrante | Contribución |
|---|---|
| Julieta Rios | Exploración de los datos y formulación del MDP; Decision Transformer y return conditioning; armado del repositorio y del pipeline; redacción del reporte. |
| Dario Benetti | IQL y barrido de hiperparámetros; líneas base y evaluación en test; experimento de calidad de logs (random contra mixto); redacción del reporte. |

## Uso de IA

Se usó un asistente de IA (Claude Code) para escribir código, scripts y borradores del reporte. Lo que se verificó, y cómo:

- **Protocolo:** los 19 tests del curso pasan y las líneas base reproducen la tabla de `PROTOCOLO.md` (Netflix, test: `group_mean` 0,742 / 0,689; `group_posterior` 0,742 / 0,707; `popularity` −0,058).
- **Evaluador por lotes** (`tprl/batch_eval.py`): `tests/test_batch_eval.py` comprueba que produce **las mismas filas** que `protocolo.evaluar.evaluate`, tanto para `group_posterior` como para el DT, en validación con warm-up.
- **No fuga del DT** (`tests/test_dt.py`): cambiar a_t, los R̂ y los estados de los pasos > t no cambia las logits del paso t. Las logits sí cambian si se altera el pasado. La política autorregresiva coincide con el forward de entrenamiento.
- **IQL** (`tests/test_iql.py`):
  - el expectil reproduce el ejemplo de la guía (τ = 0,5 → 4; τ = 0,9 → 8);
  - cada pérdida sólo genera gradiente en su red y la red objetivo no recibe gradiente;
  - un V(s_T) absurdo no cambia L_Q, así que el último paso no bootstrapea;
  - el codificador es causal.
- **Revisión de resultados:** cada número del reporte sale de los CSV de `outputs/`, generados por los scripts. No se transcribió ningún número a mano sin una fuente.

## Decisiones (en orden cronológico)

| # | Decisión | Por qué | Cómo se verificó |
|---:|---|---|---|
| 1 | Dataset **Netflix**, el único que se usa en todo el trabajo. La pregunta de la sección 5 («por qué cambia el rendimiento de `popularity` e `item_mean` entre un dataset y otro») se interpreta como el cambio entre los **logs originales y los `mixto`**. | La consigna pide elegir un dataset. Netflix es el de la tabla de referencia del protocolo (también para logs `mixto`), y train y test tienen la misma escala de ratings. | Las líneas base reproducen la tabla del protocolo. |
| 2 | Repo separado que **importa** el protocolo y los datos del repo del curso (`TP_DIR`). | La consigna pide no duplicar los datasets y así se usa el protocolo sin modificarlo. | Tests del protocolo y tabla de líneas base. |
| 3 | **Evaluador por lotes** equivalente. | Con el protocolo, una red en CPU necesita unas 400 mil llamadas por política, del orden de horas. | Igualdad exacta de filas (test). |
| 4 | Modelos chicos: DT con d = 64, 2 capas, 4 cabezas, sin dropout; IQL con GRU de d = 64. Entrenamiento: 6 épocas el DT y 5 IQL. | Sólo CPU. En CPU, el dropout ocupaba el 47 % del tiempo de cada paso (perfilado con `torch.profiler`). Hay unos 74 mil episodios, poco riesgo de sobreajuste. | Las curvas de validación no muestran sobreajuste. |
| 5 | Se oculta el grupo («desconocido») en el **30 %** de los episodios de entrenamiento, en el DT y en IQL. | Si no, el token «desconocido» nunca se entrena y el modelo no sabe qué hacer con grupo oculto. | Evaluación con grupo oculto. |
| 6 | **Bug del DT, 1: inicialización.** El embedding de ítems con N(0, 1), compartido con la salida, daba una CE inicial ≈ 25 (uniforme: 6,6). Se cambió a N(0; 0,02). | El modelo gastaba la mitad del entrenamiento sólo en volver al nivel uniforme. | Curva de CE: después del cambio arranca en ≈ 6,62. |
| 7 | **Bug del DT, 2: escala de R̂.** Con R̂/100 solo, el DT no aprendía nada: CE igual a la uniforme en todos los pasos, logits independientes de R̂ y normalizado −0,05 en validación. Se agregó una segunda entrada: el rating medio pendiente por paso, R̂_t/(H−t), centrado. | En los últimos pasos R̂ ∈ [1, 5] llegaba como 0,01–0,05 y no se distinguía. Un modelo de conteos P(a ∣ r, g) logra en t = 19 una CE 0,255 nats por debajo de la uniforme: la señal estaba en los datos. La entrada nueva es una función invertible de (R̂_t, t), así que sigue siendo un DT condicionado por retorno. | Después del cambio: CE −0,087 en t = 19; corr(logits, μ[g]) ≈ 0,6–0,86 pidiendo R̂ = 90 y negativa pidiendo R̂ = 40; normalizado en validación ≈ 0,52 con 2 épocas. El modelo con el bug se conserva en `outputs/descartado/`. |
| 8 | En IQL, cada red (Q, V, π) tiene su **propio codificador**. | Así cada pérdida actualiza sólo su red, sin decidir qué pérdida entrena un codificador común. Cuesta el triple de parámetros, pero es barato. | Test de gradientes. |
| 9 | Recompensa centrada (r − 3)/2 en IQL. | Para que β tenga una escala interpretable. Con β = 3 el peso medio de AWR es ≈ 1 (casi behavior cloning) y con β = 10 hay ≈ 4 % de pesos truncados. | Curvas `w_mean` y `w_clipped`. |
| 10 | Checkpoint de IQL al **final** del entrenamiento. El del DT, en la época de menor CE de validación, como sugiere la guía. | Las pérdidas de IQL no miden la calidad de la política. | — |
| 11 | Selección en **validación**, con 1 semilla de sesión (1.600 usuarios). Test con las 3 semillas del protocolo. | Abarata los barridos. Con 1.600 usuarios el IC 95 % es ≈ ±0,008. | — |
| 12 | Criterio de selección: el promedio del normalizado en las 4 condiciones (π para IQL; un único R̂ pedido para el DT). | Un solo modelo por método para todas las condiciones, como en un sistema real. | `outputs/eval/selection_*.json` |
| 13 | Con logs `mixto` se reutilizan τ, β, γ elegidos con logs random. El R̂ pedido del DT se vuelve a elegir en validación con `mixto`. | La guía pide «sin cambiar nada más». El soporte de retornos cambia (media 64 → 75), así que el R̂ pedido es parte del método y depende de los logs. | — |
| 14 | Dispersión: se reporta la media y el desvío **entre semillas de entrenamiento**, separados del IC 95 % por usuario (el promedio de los IC de cada semilla). | Así lo pide la consigna. | `outputs/eval/test/tabla_final_*.csv` |
| 15 | Con γ = 0, Q no depende de τ ni de β (su objetivo es sólo r): la política máx‑Q es idéntica en esas configuraciones. | Es esperable y sirve para verificar la implementación. | Barrido en validación. |
