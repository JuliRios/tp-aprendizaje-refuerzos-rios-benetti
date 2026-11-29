# Decision Transformer e IQL para recomendación secuencial

**Integrantes:** Julieta Rios y Dario Benetti
**Materia:** Aprendizaje por Refuerzos, DiploDatos 2026 (FaMAF, UNC)
**Dataset:** Netflix, el mismo en todo el trabajo.

Cada número de este reporte sale de los archivos de `outputs/`, que generan los scripts de `scripts/`. Las figuras están en [notebooks/02_resultados.ipynb](notebooks/02_resultados.ipynb) y la exploración de datos en [notebooks/01_exploracion.ipynb](notebooks/01_exploracion.ipynb). Las decisiones de diseño, con su justificación, están en [BITACORA.md](BITACORA.md).

---

## 1. Problema y formulación como MDP

Un recomendador muestra un ítem por vez a un usuario durante una sesión de **H = 20 pasos**. Después de cada recomendación, el usuario revela el rating que le dio a ese ítem (de 1 a 5). El objetivo es maximizar la suma de los ratings de la sesión. Los modelos se entrenan **offline**, sólo con sesiones ya registradas, sin interactuar con usuarios.

| Elemento | Definición |
|---|---|
| Estado s_t | Grupo del usuario (uno de 8, o «desconocido») y la historia de la sesión: los ítems recomendados y sus ratings hasta t − 1. |
| Acción a_t | Un ítem del catálogo (752 en Netflix) que no se haya recomendado antes en la sesión. |
| Recompensa r_t | El rating del ítem (1–5). |
| Horizonte | 20 pasos y la sesión termina. El último paso es terminal. |
| Descuento | γ = 1 para medir; en IQL, γ ∈ {0; 0,9} es un hiperparámetro. |

**Datos.**
- Se separan los usuarios en 90 % train y 10 % validación con `split_by_user`, así que ningún usuario aparece en los dos. Test es un conjunto aparte de usuarios.
- Quedan **73.827 episodios de train y 8.275 de validación**.
- Los logs originales los generó una política **uniforme**:
  - el rating medio es ≈ 3,22 en todas las posiciones de la sesión;
  - la correlación entre la frecuencia de un ítem y su rating medio es −0,04.
- Los retornos de esos logs tienen media 64,3 y desvío 12,7, con un rango de 26 a 97.
- Los 8 grupos son bastante distintos entre sí: su rating medio va de 2,12 a 4,16 y la correlación media entre grupos es 0,58. El grupo, entonces, es información valiosa.

## 2. Protocolo de evaluación

Se usa el protocolo común del curso sin modificarlo:
- **Simulador:** el usuario sólo puede recibir ítems que valoró, y la recompensa es su rating real.
- **Métrica principal: el retorno normalizado** = (R − R_aleatorio) / (R_oráculo − R_aleatorio). Vale 0 para la política aleatoria y 1 para el oráculo, que elige los 20 mejores ítems del usuario.
- **Métricas secundarias:** hit rate (proporción de ratings ≥ 4) y NDCG@10.
- **Condiciones:** se evalúa en **4 condiciones**: warm-up de 0 o 5 pasos, con el grupo visible u oculto. En el warm-up, el usuario ya vio 5 ítems al azar antes de que actúe la política.

Para que la evaluación de redes en CPU fuera viable, se implementó un evaluador por lotes, en `tprl/batch_eval.py`. Hay un test que comprueba que produce **exactamente las mismas filas** que `protocolo.evaluar.evaluate`.

**Selección de hiperparámetros.**
- Todas las decisiones (hiperparámetros de IQL y R̂ pedido al DT) se toman en **validación**, con una semilla de sesión.
- **Test se usó una sola vez**, con los modelos ya elegidos y las 3 semillas de sesión del protocolo.
- Cada modelo se entrenó con **3 semillas** de entrenamiento (0, 1 y 2).
- Las tablas muestran:
  - «± desvío»: el desvío **entre semillas de entrenamiento**;
  - «[IC]»: la semiamplitud del IC 95 % entre usuarios, promediada entre semillas.

## 3. Métodos

### 3.1 Decision Transformer (DT)

- **Entrada:** la secuencia (R̂_1, s_1, a_1, R̂_2, s_2, a_2, …), donde R̂_t es el retorno que falta conseguir.
  - El token de estado s_t lleva el grupo y el rating del paso anterior.
  - Cada token suma su embedding de paso y de tipo.
- **Atención:** con máscara causal. La acción a_t se predice desde el token s_t, así que sólo ve R̂_≤t, s_≤t y a_<t.
- **Pérdida:** entropía cruzada sobre el ítem logueado, enmascarando los ítems ya vistos.
- **Arquitectura:**
  - 2 capas, d = 64 y 4 cabezas;
  - la salida comparte pesos con el embedding de ítems;
  - 6 épocas, AdamW con OneCycle;
  - se guarda el checkpoint de mejor CE en validación.
- **Grupo oculto:** en el 30 % de los episodios de entrenamiento se reemplaza el grupo por «desconocido», para que el modelo aprenda esa condición.
- **Al evaluar:** se pide un retorno objetivo R̂_1 y se va descontando con las recompensas observadas.

Hubo dos errores, que se detectaron y corrigieron (Bitácora, decisiones 6 y 7):
- **Inicialización:** el embedding de ítems arrancaba con N(0, 1), lo que daba una CE inicial de 25. Se pasó a N(0; 0,02).
- **Escala de R̂:** con R̂/100 como única entrada, el modelo ignoraba el retorno pedido. En los últimos pasos R̂ ≤ 5 llegaba como ≤ 0,05 y no se distinguía. Se agregó una segunda entrada: el rating medio pendiente por paso, R̂_t/(H − t), centrado. Es una función invertible de (R̂_t, t), así que el modelo sigue condicionado por el retorno.

Hay tests que verifican que **no hay fuga de información futura**: cambiar a_t, R̂_>t o s_>t no altera las logits del paso t.

### 3.2 Implicit Q-Learning (IQL)

- **Redes:** tres, Q, V y π, cada una con su propio codificador de la historia (una GRU con d = 64), más una red objetivo Q̄ que se actualiza por Polyak (λ = 0,005).
- **Recompensa:** centrada, (r − 3)/2, para que β tenga una escala interpretable.

Las tres pérdidas siguen la guía:
- **V:** regresión por **expectil** τ hacia Q̄(s, a). Aproxima el máximo de Q **sobre las acciones de los datos**, sin evaluar acciones fuera de ellos.
- **Q:** TD hacia r + γ·V(s′). En el paso terminal no se bootstrapea.
- **π:** behavior cloning pesado por exp(β·(Q̄ − V)), con los pesos truncados en 100 (AWR).

Se evalúan **dos políticas**: π, y «máx Q», que elige argmax_a Q(s, a) sobre todo el catálogo.

**Barrido de hiperparámetros**, en validación con logs random: γ ∈ {0; 0,9} × τ ∈ {0,7; 0,9} × β ∈ {3; 10}.

## 4. Resultados

### 4.1 Selección en validación (logs random)

**IQL.** La tabla muestra el normalizado de π, promediado en las 4 condiciones:

| γ | τ | β | π | máx Q |
|---:|---:|---:|---:|---:|
| 0 | 0,7 | 3 | 0,605 | 0,608 |
| 0 | 0,9 | 3 | 0,605 | 0,608 |
| 0,9 | 0,7 | 3 | 0,606 | 0,596 |
| **0,9** | **0,7** | **10** | **0,607** | 0,596 |
| 0,9 | 0,9 | 10 | 0,602 | 0,592 |

Con 1.600 usuarios, el IC 95 % es ≈ ±0,008, así que **todas las configuraciones de π son estadísticamente equivalentes**. Se eligió γ = 0,9, τ = 0,7 y β = 10, que es la de mayor promedio. Como referencia con γ = 0 se dejó τ = 0,9, β = 3.

Con γ = 0, máx Q no depende de τ ni de β, porque Q sólo aprende r y no usa V. Eso se observa (0,608 en todas) y sirve como chequeo de la implementación.

**DT.** Se probaron retornos pedidos en los percentiles del soporte de los logs (p10 … p99 y el máximo) y por encima del máximo. En validación con logs random, el normalizado medio fue:

| R̂ pedido | 46 (p10) | 65 (p50) | 81 (p90) | 89 (p99) | 97 (máx) | 102 | 120 |
|---|---:|---:|---:|---:|---:|---:|---:|
| normalizado | −0,51 | −0,06 | 0,37 | 0,51 | 0,55 | 0,55 | **0,55** |

Desde el máximo observado, el rendimiento se **estabiliza**. Se eligió R̂ = 120, aunque la diferencia con 97 está dentro del ruido.

### 4.2 Tabla final en test (logs random)

Retorno normalizado en test: media ± desvío entre 3 semillas de entrenamiento [semiamplitud del IC 95 %]. Fuente: `outputs/eval/test/tabla_final_random.md`.

| Política | visible, w0 | oculto, w0 | visible, w5 | oculto, w5 |
|:--|:--|:--|:--|:--|
| DT (R̂ = 120) | 0,677 ± 0,003 [0,005] | 0,647 ± 0,034 [0,005] | 0,691 ± 0,004 [0,006] | 0,665 ± 0,035 [0,006] |
| IQL π (γ = 0,9) | 0,706 ± 0,005 [0,006] | 0,631 ± 0,010 [0,005] | 0,707 ± 0,002 [0,006] | 0,673 ± 0,005 [0,006] |
| IQL máx Q (γ = 0,9) | 0,701 ± 0,008 [0,005] | 0,610 ± 0,013 [0,005] | 0,710 ± 0,006 [0,005] | 0,654 ± 0,010 [0,005] |
| IQL π (γ = 0) | 0,720 ± 0,002 [0,005] | 0,619 ± 0,013 [0,005] | 0,730 ± 0,004 [0,005] | 0,671 ± 0,014 [0,005] |
| IQL máx Q (γ = 0) | 0,721 ± 0,006 [0,005] | 0,647 ± 0,010 [0,005] | 0,730 ± 0,005 [0,005] | 0,675 ± 0,004 [0,005] |
| `group_posterior` | **0,742** [0,005] | **0,707** [0,005] | **0,749** [0,005] | **0,729** [0,005] |
| `group_mean` | 0,742 [0,005] | 0,689 [0,005] | 0,749 [0,005] | 0,705 [0,005] |
| `item_mean` | 0,689 [0,005] | 0,689 [0,005] | 0,705 [0,005] | 0,705 [0,005] |
| `popularity` | −0,058 [0,007] | −0,058 [0,007] | −0,117 [0,009] | −0,117 [0,009] |
| `random` (= política de los logs) | −0,002 [0,005] | −0,002 [0,005] | 0,003 [0,006] | 0,003 [0,006] |

En hit rate y NDCG@10 el orden es similar. Por ejemplo, con el grupo visible y warm-up 0:
- IQL máx Q (γ = 0): hit 0,909 y NDCG 0,927;
- DT: hit 0,882 y NDCG 0,918;
- `group_posterior`: hit 0,918 y NDCG 0,936.

**Lectura.**
1. **Todos los modelos superan con amplitud a la política que generó los datos**: normalizado ≈ 0,7 contra ≈ 0. Esto es lo central del RL offline: con logs aleatorios, imitar no sirve, y los dos métodos extraen del retorno o de Q la información de qué ítems son buenos.
2. **Ninguno supera a `group_posterior`, ni a `group_mean` con el grupo visible.** En este simulador, el rating no depende de la historia, salvo como evidencia del grupo. Por eso la política óptima es, aproximadamente, «recomendar el ítem con mayor media en el grupo (posterior) del usuario». Las líneas base estiman esa media directamente, por conteo. Las redes la aprenden de forma indirecta y con ruido, y pierden entre 2 y 6 puntos.
3. **Con el grupo oculto, la brecha es mayor.** `group_posterior` infiere el grupo con Bayes a partir de los ratings. Las redes tienen que aprenderlo, y sólo vieron un 30 % de episodios sin grupo. El DT y IQL máx Q (γ = 0) quedan en 0,647, por debajo incluso de `item_mean` (0,689).
4. **El warm-up ayuda poco**, porque los 5 ratings dan algo de información sobre el grupo cuando está oculto.
5. **La variabilidad entre semillas es chica (≤ 0,01), salvo en el DT con grupo oculto (± 0,034).** Ahí una semilla generaliza peor: la condición «desconocido» se entrena con menos datos y es la menos estable.

### 4.3 Return conditioning del DT

Retorno obtenido (con γ = 1) en función del retorno pedido, en test con logs random, grupo visible y warm-up 0. Es la media de 3 semillas; los desvíos son ≤ 1. Fuente: `outputs/eval/test/dt_rc_random.csv`.

| R̂ pedido | 46 | 57 | 65 | 73 | 81 | 89 | 97 | 102 | 120 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R obtenido | 48,0 | 57,4 | 65,1 | 72,8 | 80,1 | 85,8 | 87,9 | 88,0 | 88,0 |

- **Dentro del soporte, el DT obedece:** entre 46 y 81, lo que obtiene coincide con lo pedido con un error de ±2. El modelo también sabe recomendar **mal** a propósito, lo que muestra que aprendió la relación entre ítems y ratings en ambos sentidos.
- **En el extremo alto, se satura:** desde R̂ ≈ 89 (p99) obtiene menos que lo pedido y, por encima del máximo observado (97), no gana nada más. El DT sólo interpola dentro de los retornos que vio, y no extrapola a sesiones mejores que las de los logs.
- **Por grupo**, el techo depende de qué tan buenos son los ítems disponibles para ese grupo:
  - el grupo 4 llega a 95 y el grupo 0 a 94;
  - el grupo 7, el de ratings más bajos, se planta en 75 aunque se le pidan 120.

  Para esos usuarios, un retorno de 89 no existe.
- **Con logs mixto el panorama es similar:**
  - el retorno obtenido con el grupo visible crece de 61 (pidiendo 57) a 89,4 (pidiendo 95) y se estabiliza;
  - en validación, el óptimo estuvo en **R̂ = 95 (el p99)**;
  - pedir 120, fuera del soporte, empeora un poco (normalizado 0,715 contra 0,722 en test).
- **Una anomalía, con grupo oculto en mixto:** pidiendo retornos bajos (57), el DT obtiene 79, es decir, **no logra recomendar mal**. Nuestra hipótesis es la siguiente:
  - en los logs mixto, las sesiones malas son casi todas del componente aleatorio (ε = 1);
  - lo que las hace malas es un patrón de ítems que depende del grupo;
  - sin el grupo, el modelo no puede reproducirlo y recae en los ítems frecuentes de los logs, que son buenos.

  No lo verificamos más allá de esta observación.

### 4.4 IQL: γ = 0 contra γ = 0,9, y π contra máx Q

- **γ = 0 rinde igual o mejor que γ = 0,9** (en test, máx Q: 0,721 contra 0,701 con el grupo visible). Es coherente con el simulador: el rating de un ítem no depende de lo recomendado antes, así que el problema es casi un bandit contextual por paso. El único valor de mirar a futuro es informativo: aprender el grupo cuando está oculto, o no repetir. Con γ = 0,9:
  - el objetivo de Q suma el error de V(s′), que es un estimado bootstrapeado y con ruido;
  - la varianza crece sin ganar señal.
- **Con γ = 0,9, π supera levemente a máx Q** (0,706 contra 0,701 visible; 0,631 contra 0,610 oculto). Las dos políticas usan la misma Q, pero:
  - **máx Q** evalúa argmax sobre los 752 ítems, incluso ítems y contextos poco vistos, donde Q extrapola. Es el **error de extrapolación** del RL offline: el máximo tiende a elegir justo las acciones cuyo Q está sobreestimado;
  - **π** queda restringida al soporte de los datos, porque es behavior cloning pesado.
- **Con γ = 0 la diferencia casi desaparece.** Q es una regresión directa de r, sin bootstrapping, y está bien estimada en todo el catálogo, porque los logs aleatorios cubren todos los ítems de manera uniforme.
- Con logs mixto, la cobertura es desigual y la ventaja de π crece: 0,736 contra 0,697 con el grupo visible y 0,688 contra 0,595 con el grupo oculto. Es lo que predice el argumento de extrapolación.

### 4.5 Calidad de los logs: de random a mixto

- **Logs mixto:** los genera el «sistema anterior» del protocolo.
  - Elige ítems con un softmax de la media del ítem en el grupo (τ = 0,25).
  - Cada sesión toma un ε ∈ {0; 0,25; 0,5; 1} de exploración uniforme.
  - El retorno medio de los logs sube de 64,3 a **74,6**, con estos valores según ε: ε = 0 → 82,4; ε = 0,25 → 78,0; ε = 0,5 → 73,6; ε = 1 → 64,2.
- **Reentrenamiento:** se reentrenaron el DT e IQL **sin cambiar nada más**, con los mismos τ, β y γ elegidos con logs random. Sólo se volvió a elegir el R̂ pedido del DT, porque el soporte de retornos cambia.

Tabla en test con logs mixto, como fuente `outputs/eval/test/tabla_final_mixto.md`:

| Política | visible, w0 | oculto, w0 | visible, w5 | oculto, w5 |
|:--|:--|:--|:--|:--|
| DT (R̂ = 95) | 0,722 ± 0,003 | 0,671 ± 0,003 | 0,736 ± 0,004 | 0,644 ± 0,066 |
| IQL π | **0,736 ± 0,000** | **0,688 ± 0,004** | **0,745 ± 0,001** | **0,709 ± 0,003** |
| IQL máx Q | 0,697 ± 0,002 | 0,595 ± 0,017 | 0,714 ± 0,003 | 0,665 ± 0,015 |
| sistema anterior (ε = 0) | 0,593 | 0,542 | 0,595 | 0,546 |
| `group_posterior` | 0,741 | 0,705 | 0,750 | 0,727 |
| `group_mean` | 0,741 | 0,672 | 0,750 | 0,695 |
| `item_mean` | 0,672 | 0,672 | 0,695 | 0,695 |
| `popularity` | 0,688 | 0,688 | 0,704 | 0,704 |

Los IC 95 % son de ≈ 0,005 en todas las celdas.

**¿Superan al sistema que generó los datos?** Sí:
- todos los modelos le ganan al sistema anterior en su versión más explotadora (ε = 0, normalizado 0,593);
- con más razón le ganan a la mezcla con exploración que realmente generó los logs.

El motivo es que el sistema anterior samplea con temperatura entre 25 y 200 ítems y elige a menudo ítems subóptimos, mientras que DT e IQL se quedan con la parte buena de sus decisiones:
- el **DT**, condicionando en un retorno alto;
- **IQL**, pesando con la ventaja.

**¿Qué cambia en los modelos?**
- **El DT mejora mucho:** de 0,677 a 0,722 con el grupo visible. Con logs mejores, hay más ejemplos de sesiones de alto retorno y el R̂ pedido (95) queda dentro del soporte.
- **IQL π mejora:** de 0,706 a 0,736, y queda **a 0,005 de `group_posterior`**, dentro del IC con el grupo visible. Con datos que ya se concentran en buenas acciones, el behavior cloning pesado arranca de una política mejor.
- **IQL máx Q no mejora:** 0,697 con el grupo visible y 0,595 con el grupo oculto. Con una cobertura desigual del catálogo, el argmax sobre ítems poco vistos se equivoca más (sección 4.4).
- **El DT con grupo oculto y warm-up 5 tiene un desvío alto (± 0,066):** una semilla se degrada en esa condición.

**¿Por qué cambian `popularity` e `item_mean`?** Es un efecto de **sesgo de selección**: estas líneas base no cambian de algoritmo, sino de datos.

- **`popularity` pasa de −0,058 a 0,688.**
  - Con logs uniformes, la frecuencia de un ítem no tiene relación con su calidad (correlación −0,04). Por eso `popularity` rinde como el azar, o algo peor.
  - Con logs mixto, el sistema anterior **muestra más los ítems que cree buenos**, así que la frecuencia pasa a ser un proxy de la calidad.
  - Es decir, `popularity` aprende la política del sistema anterior sin el contexto del grupo. Por eso queda cerca de `item_mean`.
- **`item_mean` baja de 0,689 a 0,672.**
  - Con logs uniformes, la media de un ítem es un estimador insesgado de su calidad para un usuario al azar.
  - Con logs mixto, cada ítem se muestra sobre todo **a los grupos a los que les gusta**. La media observada queda inflada para los ítems de nicho, y la de los ítems «generalistas» casi no cambia.
  - El ranking de `item_mean` se distorsiona y empeora en test, donde los usuarios vienen de todos los grupos.
- **`group_mean` y `group_posterior` casi no cambian** (0,742 → 0,741). Condicionan por el grupo, que es justamente la variable que determina la selección del sistema anterior. Dentro de cada grupo, la selección depende de la media del grupo y no del rating del usuario, así que el sesgo desaparece en gran parte.

El notebook 02 tiene un gráfico de este efecto: media del ítem estimada con random contra mixto, y frecuencia contra calidad.

## 5. DT contra IQL: comparación

| | DT | IQL |
|---|---|---|
| Qué aprende | Una distribución de acciones condicionada al retorno pedido: «qué haría alguien que termina con R̂». | Una función de valor Q(s, a) y una política que imita las acciones con ventaja positiva. |
| Con logs aleatorios | 0,677 (visible, w0). Funciona, pero necesita pedir un R̂ en el borde del soporte y se satura. | 0,70–0,72. Mejor que el DT, en especial con γ = 0. |
| Con logs mixto | 0,722. Gana más con mejores logs: depende de que haya trayectorias buenas. | π: 0,736, el mejor modelo. Máx Q no mejora. |
| Grupo oculto | El más inestable entre semillas. | π, estable; máx Q pierde por extrapolación. |
| Controlabilidad | Sí: obtiene ≈ lo pedido dentro del soporte (sección 4.3). | No, sólo maximiza. |
| Costo | Atención sobre 60 tokens; entrena ≈ 80 s por época en CPU. | Tres GRU más un objetivo; similar. |

**Conclusión.**
- En este problema, **IQL (π) es el mejor de los dos métodos**, y con logs mixto alcanza a la mejor línea base con el grupo visible. **El DT es más sensible a la calidad de los logs**, pero aporta algo que IQL no tiene: controlar el retorno pedido.
- **Ningún método supera a `group_posterior`.** El simulador casi no tiene dinámica: el rating no depende de la historia, salvo como evidencia del grupo. Además, la línea base ya incorpora la estructura correcta, que es la media por grupo más la inferencia bayesiana del grupo.
- Lo que el RL offline sí demuestra es **mejorar muchísimo respecto de la política que generó los datos**, tanto con logs aleatorios como con los del sistema anterior.

## 6. Limitaciones

- **Recursos:** sólo CPU. Los modelos son chicos (d = 64), con pocas épocas (5–6) y un barrido de IQL reducido (8 configuraciones, 1 semilla en validación). No se barrieron hiperparámetros del DT, salvo el R̂ pedido.
- **Grupo oculto:** se entrenó con un 30 % fijo de episodios sin grupo. Una proporción mayor, o una inferencia explícita del grupo, probablemente achicaría la brecha con `group_posterior`.
- **Cambio en la entrada del DT:** agregar el rating medio pendiente por paso es un cambio respecto del DT original. Lo justificamos en la Bitácora, pero hace que la comparación con el paper no sea literal.
- **Checkpoint de IQL:** se toma al final del entrenamiento, sin early stopping, porque sus pérdidas no miden la calidad de la política.
- **Validación con una sola semilla de sesión:** las diferencias entre configuraciones de IQL quedan dentro del IC. La selección, en la práctica, es entre configuraciones equivalentes.
- **Hipótesis sin verificar:** la anomalía del DT con grupo oculto y R̂ bajo en mixto (sección 4.3) queda como hipótesis.
- **Representatividad del simulador:** el usuario no tiene memoria y su rating no depende del orden. Eso limita qué tan representativos son los resultados de un sistema real, donde la secuencia sí importa.

## Reproducción

Ver [README.md](README.md). En resumen:

```bash
pip install -r requirements.txt
PY=python bash scripts/pipeline.sh
```

El pipeline es secuencial y retomable: si se corta, continúa desde lo último que terminó. En CPU tarda ≈ 4 horas.
