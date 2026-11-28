"""Genera los notebooks del TP (luego se ejecutan con nbconvert).

    python notebooks/make_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploracion.ipynb
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c) for c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return n


SETUP = """import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import tprl  # agrega el protocolo del curso al path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.precision", 3)
FIG = ROOT / "outputs" / "figuras"; FIG.mkdir(parents=True, exist_ok=True)"""

exploracion = [
    "md:# 1. Exploración de datos y formulación del problema\n\nDataset: **Netflix** (752 ítems, 8 grupos). "
    "Se compara con Goodreads sólo donde la consigna lo pide (popularity / item_mean entre datasets).",
    SETUP,
    """from protocolo.datos import load_train, load_test, split_by_user, num_items, make_episodes
from tprl.paths import TP_DIR
dataset = "netflix"
n_items = num_items(dataset)
train_all = load_train(dataset)
train, val = split_by_user(train_all)
test = load_test(dataset)
print(len(train_all), "usuarios de train;", len(train), "ajuste /", len(val), "validación;", len(test), "test")
print("ítems:", n_items)
assert not ({u.user_id for u in train} & {u.user_id for u in val}), "train y val comparten usuarios"
u = train[0]; print(u.user_id, u.group, len(u.items), u.items[:6], u.ratings[:6])""",
    "md:## 1.1 Qué representa cada campo\n\n"
    "- `user_id`: identificador del usuario sintético (en test es la posición en el JSON, sin relación con train).\n"
    "- `group` (0–7): segmento de gustos. Dentro de un grupo los gustos esperados son iguales: lo que distingue a "
    "dos usuarios del mismo grupo es ruido.\n"
    "- `items`: IDs de ítems (0–751), sin atributos. En train, en el orden registrado (25–200 por usuario, sin "
    "repetir). En test, todos los ítems del catálogo en orden de ID (**no** es orden de consumo).\n"
    "- `ratings`: valoración 1–5 alineada con `items`. Es la recompensa.\n"
    "- `groups/*.csv` (μ, σ, conteos por grupo e ítem): parámetros del generador. Se usan **sólo para analizar**.",
    """rows = [(u.user_id, u.group, pos, item, r) for u in train for pos, (item, r) in enumerate(zip(u.items, u.ratings))]
df = pd.DataFrame(rows, columns=["user_id", "group", "pos", "item", "rating"])
print(df.shape); df.head()""",
    "md:## 1.2 ¿Cómo se generaron los logs?\n\nEn RL offline la política de registro determina qué se puede aprender.",
    """by_pos = df.groupby(pd.cut(df.pos, [0, 10, 25, 50, 100, 200], right=False), observed=True).rating.agg(["mean", "count"])
print("Rating medio según la posición en la trayectoria:"); display(by_pos)
by_item = df.groupby("item").rating.agg(["mean", "count"])
print("Correlación frecuencia del ítem vs su rating medio:", round(by_item["mean"].corr(by_item["count"]), 3))""",
    """# groups/*.csv: 8 filas (grupos) × n_items columnas, sin encabezado. SÓLO para análisis.
def load_groups(name, ds):
    return pd.read_csv(TP_DIR / f"data/groups/{name}_{ds}8.csv", header=None).values.astype(float)
mu = load_groups("mu", "netflix")
print("μ:", mu.shape)
# promedios empíricos por grupo e ítem en train vs μ del generador
emp = df.groupby(["group", "item"]).rating.mean().unstack().reindex(columns=range(n_items)).values
ok = ~np.isnan(emp)
print("corr(media empírica por grupo-ítem, μ) =", round(np.corrcoef(emp[ok], mu[:, :n_items][ok])[0, 1], 3))""",
    "md:**Conclusión.** El rating medio no cambia con la posición y la frecuencia de un ítem no se relaciona con su "
    "calidad: la política de registro es **uniforme al azar**. Por eso `popularity` no aporta nada y el DT, que "
    "imita las acciones registradas, sólo puede aprender a través de la relación entre retorno pendiente y acción.",
    "md:## 1.3 Distribuciones",
    """fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
df.rating.value_counts(normalize=True).sort_index().plot.bar(ax=ax[0], color="#4C72B0"); ax[0].set_title("Ratings (global)")
pd.crosstab(df.group, df.rating, normalize="index").plot.bar(stacked=True, ax=ax[1], colormap="RdYlGn"); ax[1].set_title("Ratings por grupo"); ax[1].legend(title="rating", fontsize=7)
pd.Series([len(u.items) for u in train]).plot.hist(bins=30, ax=ax[2], color="#55A868"); ax[2].set_title("Ítems por usuario")
plt.tight_layout(); plt.savefig(FIG / "exploracion_distribuciones.png", dpi=120); plt.show()
display(df.groupby("group").rating.agg(["mean", "std", "count"]))""",
    """# ¿Qué tan distintos son los grupos? Correlación entre los ratings medios por ítem de cada par de grupos
G = df.groupby(["item", "group"]).rating.mean().unstack()
C = G.corr()
fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(C, vmin=-1, vmax=1, cmap="coolwarm"); plt.colorbar(im)
for i in range(8):
    for j in range(8):
        ax.text(j, i, f"{C.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
ax.set_title("Correlación de ratings medios por ítem entre grupos"); ax.set_xlabel("grupo"); ax.set_ylabel("grupo")
plt.tight_layout(); plt.savefig(FIG / "exploracion_corr_grupos.png", dpi=120); plt.show()
print("correlación media fuera de la diagonal:", round(C.values[~np.eye(8, dtype=bool)].mean(), 3))""",
    """# Cuánto se gana conociendo el grupo: dispersión de μ entre grupos para cada ítem
spread = mu[:, :n_items].max(0) - mu[:, :n_items].min(0)
print("rango medio de μ entre grupos por ítem:", spread.mean().round(2))
print("ejemplo de la guía (ítems 144, 3, 573):"); display(pd.DataFrame(mu[:, [144, 3, 573]].T, index=[144, 3, 573]).round(1))""",
    "md:## 1.4 Trayectorias y retorno pendiente\n\n"
    "Cada usuario se corta en tramos de 20 pasos consecutivos (`make_episodes`); el sobrante se descarta. "
    "R̂_t se calcula **dentro** del episodio: R̂_t = Σ_{k≥t} r_k, con R̂_{t+1} = R̂_t − r_t.",
    """ep = make_episodes(train, 20); ep_val = make_episodes(val, 20)
rtg = ep.returns_to_go()
print("episodios train:", ep.items.shape, " val:", ep_val.items.shape)
assert np.allclose(rtg[:, :-1] - rtg[:, 1:], ep.ratings[:, :-1])  # R̂_{t+1} = R̂_t − r_t
assert np.allclose(rtg[:, -1], ep.ratings[:, -1])
assert all(len(set(r)) == 20 for r in ep.items[:2000]), "repeticiones dentro de un episodio"
rets = rtg[:, 0]
print(pd.Series(rets).describe(percentiles=[.1, .25, .5, .75, .9, .99]).round(1))""",
    """from tprl.common import load_bundle
mix = load_bundle("netflix", "mixto")
rets_mix = mix.train_eps.ratings.sum(1)
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(rets, bins=np.arange(20, 101, 2), alpha=.6, density=True, label=f"random (media {rets.mean():.1f})")
ax.hist(rets_mix, bins=np.arange(20, 101, 2), alpha=.6, density=True, label=f"mixto (media {rets_mix.mean():.1f})")
ax.set_xlabel("retorno de un episodio de train (20 pasos)"); ax.legend(); ax.set_title("Soporte de retornos en train")
plt.tight_layout(); plt.savefig(FIG / "exploracion_retornos.png", dpi=120); plt.show()
from protocolo.logs import logged_episodes
from tprl.paths import logs_cache
eps = logged_episodes("mixto", mix.train_users, mix.train_users, n_items, 20, 0, logs_cache("netflix", "mixto", "train")).epsilons
print("mixto: retorno medio y cantidad de episodios según el ε de la sesión")
display(pd.DataFrame({"ret": rets_mix, "eps": eps}).groupby("eps").ret.agg(["mean", "count"]).round(1))""",
    "md:## 1.5 Formulación como MDP\n\n"
    "| Elemento | Definición |\n|---|---|\n"
    "| Estado s_t | grupo (o «desconocido» si está oculto), pares (ítem, rating) ya revelados en la sesión y el paso t |\n"
    "| Acción a_t | ítem a mostrar, entre los no mostrados (y, en validación, con rating conocido) |\n"
    "| Recompensa r_t | rating del ítem, revelado **después** de mostrarlo |\n"
    "| Transición | se agrega (a_t, r_t) al historial; los ratings no dependen del orden |\n"
    "| Horizonte | H = 20; el paso 19 es terminal |\n"
    "| Descuento | evaluación sin descontar (γ = 1); IQL se entrena con γ ∈ {0; 0,9} |\n\n"
    "**Información que necesita cada modelo.** Con grupo visible, el grupo casi resume al usuario (los ratings son "
    "μ[g, i] + ruido): una política que sólo mira el grupo puede ser casi óptima. Con grupo oculto, el historial "
    "(a, r) es la única fuente para inferir el grupo, como hace `group_posterior`. El DT recibe además R̂_t. "
    "IQL usa el historial para Q, V y π. Como los ratings no dependen del orden, el único valor «secuencial» es "
    "**informativo**: una recomendación revela algo del grupo que mejora las siguientes.\n\n"
    "**Particiones.** `split_by_user` (90/10, estratificado por grupo, semilla 0): ninguna valoración de "
    "validación llega al entrenamiento. Test (1.600 usuarios nuevos) se usa una sola vez.",
    """# Popularity / item_mean entre datasets: frecuencia vs calidad en Goodreads
gr = load_train("goodreads")
dg = pd.DataFrame([(u.group, it, r) for u in gr for it, r in zip(u.items, u.ratings)], columns=["group", "item", "rating"])
bi = dg.groupby("item").rating.agg(["mean", "count"])
print("Goodreads: corr(frecuencia, rating medio) =", round(bi["mean"].corr(bi["count"]), 3),
      "| Netflix:", round(by_item["mean"].corr(by_item["count"]), 3))
print("CV de la frecuencia por ítem — Goodreads:", round(bi["count"].std() / bi["count"].mean(), 3),
      "Netflix:", round(by_item["count"].std() / by_item["count"].mean(), 3))""",
]

resultados = [
    "md:# 2. Resultados: entrenamiento, evaluación, return conditioning y calidad de logs\n\n"
    "Lee los CSV generados por `scripts/run.py` y produce las figuras de `outputs/figuras/`.",
    SETUP,
    """RUNS = ROOT / "outputs/runs"; EVAL = ROOT / "outputs/eval"
import json
sel = {k: json.loads((EVAL / f"selection_{k}.json").read_text()) for k in ("random", "mixto") if (EVAL / f"selection_{k}.json").exists()}
sel""",
    "md:## 2.1 Curvas de entrenamiento (sin recortes)",
    """fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
for logs, ax in zip(("random", "mixto"), axes):
    for s in (0, 1, 2):
        p = RUNS / f"dt_netflix_{logs}_s{s}/curvas.csv"
        if not p.exists(): continue
        c = pd.read_csv(p)
        ax.plot(c.step[c.train_ce.notna()], c.train_ce.dropna(), alpha=.5, label=f"train s{s}")
        ax.plot(c.step[c.val_ce.notna()], c.val_ce.dropna(), "o-", label=f"val s{s}")
    ax.axhline(np.log(752), ls="--", c="k", label="uniforme log(752)")
    ax.set_title(f"DT — cross-entropy ({logs})"); ax.set_xlabel("paso"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "curvas_dt.png", dpi=120); plt.show()""",
    """def iql_curves(run, title, fname):
    c = pd.read_csv(run / "curvas.csv")
    keys = ["loss_v", "loss_q", "loss_pi", "w_mean", "w_clipped", "v_mean"]
    fig, axes = plt.subplots(1, len(keys), figsize=(20, 3.2))
    for k, ax in zip(keys, axes):
        if f"train_{k}" in c: ax.plot(c.step, c[f"train_{k}"], label="train", alpha=.8)
        if f"val_{k}" in c:
            m = c[f"val_{k}"].notna(); ax.plot(c.step[m], c[f"val_{k}"][m], "o-", label="val")
        ax.set_title(k); ax.set_xlabel("paso")
    axes[0].legend(); fig.suptitle(title); plt.tight_layout(); plt.savefig(FIG / fname, dpi=120); plt.show()

cfg = sel["random"]["iql"]
for logs in ("random", "mixto"):
    run = RUNS / f"iql_netflix_{logs}_g{cfg['gamma']}_t{cfg['tau']}_b{cfg['beta']}_s0"
    if run.exists(): iql_curves(run, f"IQL {logs} γ={cfg['gamma']} τ={cfg['tau']} β={cfg['beta']} (semilla 0)", f"curvas_iql_{logs}.png")
g0 = sel["random"]["iql_gamma0"]
run = RUNS / f"iql_netflix_random_g{g0['gamma']}_t{g0['tau']}_b{g0['beta']}_s0"
if run.exists(): iql_curves(run, f"IQL random γ=0 τ={g0['tau']} β={g0['beta']} (semilla 0)", "curvas_iql_random_gamma0.png")""",
    "md:## 2.2 Selección en validación",
    """g = pd.read_csv(EVAL / "val/iql_grid_random.csv")
pu = g.groupby(["user_id", "gamma", "tau", "beta", "policy", "warmup", "group_visible"]).normalized.mean().reset_index()
t = pu.groupby(["gamma", "tau", "beta", "policy", "warmup", "group_visible"]).normalized.mean().unstack(["warmup", "group_visible"])
t["promedio"] = t.mean(1); display(t.round(3))""",
    """vb = pd.read_csv(ROOT / "outputs/baselines/netflix_random_val/resumen.csv", header=[0, 1], index_col=[0, 1, 2])
print("Líneas base en validación (random):"); display(vb["normalized"]["mean"].unstack([1, 2]).round(3))""",
    "md:## 2.3 Tabla final en test",
    """for logs in ("random", "mixto"):
    p = EVAL / f"test/tabla_final_{logs}.md"
    if p.exists(): print(f"### logs = {logs}\\n" + p.read_text(encoding="utf-8") + "\\n")""",
    """def plot_final(logs):
    t = pd.read_csv(EVAL / f"test/tabla_final_{logs}.csv")
    conds = [(0, True), (0, False), (5, True), (5, False)]
    pols = list(dict.fromkeys(t.policy))
    fig, ax = plt.subplots(figsize=(13, 4))
    w = 0.8 / len(pols)
    for i, p in enumerate(pols):
        d = t[t.policy == p].set_index(["warmup", "group_visible"]).reindex(conds)
        ax.bar(np.arange(4) + i * w, d["mean"], w, yerr=d["sd_seeds"].fillna(0), capsize=2, label=p)
    ax.set_xticks(np.arange(4) + 0.4 - w / 2, ["visible w0", "oculto w0", "visible w5", "oculto w5"])
    ax.set_ylabel("retorno normalizado"); ax.set_ylim(min(-0.15, t["mean"].min() - .05), 0.85)
    ax.axhline(0, c="k", lw=.6); ax.legend(fontsize=7, ncol=3); ax.set_title(f"Test — logs {logs} (barras: desvío entre semillas)")
    plt.tight_layout(); plt.savefig(FIG / f"final_{logs}.png", dpi=120); plt.show()
for logs in ("random", "mixto"):
    if (EVAL / f"test/tabla_final_{logs}.csv").exists(): plot_final(logs)""",
    "md:## 2.4 Return conditioning (test)",
    """def rc_plots(logs):
    rc = pd.read_csv(EVAL / f"test/dt_rc_{logs}.csv")
    sup = sel[logs]["dt_support"]; chosen = sel[logs]["dt_target"]
    conds = [(0, True), (0, False), (5, True), (5, False)]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4), sharey=True)
    for (w, v), ax in zip(conds, axes):
        d = rc[(rc.warmup == w) & (rc.group_visible == v)]
        per_seed = d.groupby(["train_seed", "target"]).full_return.mean().unstack(0)
        m, s = per_seed.mean(1), per_seed.std(1)
        ax.errorbar(m.index, m, yerr=s, fmt="o-", c="k", label="agregado (± desvío semillas)", zorder=5)
        for gr, dg in d.groupby("group"):
            ax.plot(*zip(*dg.groupby("target").full_return.mean().items()), alpha=.6, lw=1, label=f"g{gr}")
        lim = [20, 125]; ax.plot(lim, lim, "--", c="gray", label="diagonal")
        ax.axvspan(sup["min"], sup["max"], color="green", alpha=.06, label="soporte train")
        ax.axvline(sup["max"], c="green", ls=":", label="máx. train")
        ax.axvline(chosen, c="red", ls="-.", label=f"elegido en val ({chosen:g})")
        ax.set_title(f"{'visible' if v else 'oculto'}, warm-up {w}"); ax.set_xlabel("retorno pedido (20 pasos)")
    axes[0].set_ylabel("retorno obtenido (20 pasos, incl. warm-up)"); axes[-1].legend(fontsize=6, ncol=2)
    fig.suptitle(f"DT — retorno pedido vs obtenido (logs {logs})"); plt.tight_layout()
    plt.savefig(FIG / f"rc_{logs}.png", dpi=120); plt.show()
    pu = d = rc.groupby(["train_seed", "target", "warmup", "group_visible", "user_id"]).normalized.mean().reset_index()
    tab = pu.groupby(["train_seed", "target", "warmup", "group_visible"]).normalized.mean().groupby(["target", "warmup", "group_visible"]).agg(["mean", "std"]).unstack(["warmup", "group_visible"])
    display(tab.round(3))
    byg = rc[(rc.warmup == 0) & (~rc.group_visible)].groupby(["target", "group"]).normalized.mean().unstack()
    print("normalizado por grupo (oculto, w0):"); display(byg.round(3))
    byg = rc[(rc.warmup == 0) & (rc.group_visible)].groupby(["target", "group"]).normalized.mean().unstack()
    print("normalizado por grupo (visible, w0):"); display(byg.round(3))
for logs in ("random", "mixto"):
    if (EVAL / f"test/dt_rc_{logs}.csv").exists(): rc_plots(logs)""",
    "md:## 2.5 Resultados por grupo (test, modelos finales)",
    """def by_group(logs):
    frames = []
    for f in (EVAL / f"test/final_{logs}").glob("*/sesiones.csv"):
        frames.append(pd.read_csv(f))
    base = pd.read_csv(ROOT / f"outputs/baselines/netflix_{logs}_test/sesiones.csv")
    allr = pd.concat(frames + [base.assign(train_seed=0)], ignore_index=True)
    pu = allr.groupby(["policy", "warmup", "group_visible", "group", "train_seed", "user_id"]).normalized.mean().reset_index()
    t = pu.groupby(["policy", "warmup", "group_visible", "group"]).normalized.mean().unstack("group")
    return t
for logs in ("random", "mixto"):
    if (EVAL / f"test/final_{logs}").exists():
        t = by_group(logs); print(f"logs={logs}, warm-up 0, grupo oculto"); display(t.xs((0, False), level=(1, 2)).round(3))""",
    "md:## 2.6 Calidad de los logs: cambio random → mixto",
    """rows = []
for logs in ("random", "mixto"):
    p = EVAL / f"test/tabla_final_{logs}.csv"
    if p.exists():
        rows.append(pd.read_csv(p).assign(logs=logs))
if rows:
    t = pd.concat(rows)
    t["policy_base"] = t.policy.str.replace(r"DT \\(R̂=.*\\)", "DT", regex=True)
    w0 = t[t.warmup == 0].pivot_table(index="policy_base", columns=["logs", "group_visible"], values="mean")
    display(w0.round(3))""",
    """# Sesgo de selección: rating medio por ítem en logs mixto vs μ promedio entre grupos (lo que item_mean debería estimar)
from tprl.common import load_bundle
from protocolo.datos import load_train
mix = load_bundle("netflix", "mixto")
e = mix.train_eps
dm = pd.DataFrame({"item": e.items.ravel(), "rating": e.ratings.ravel(), "group": np.repeat(e.groups, 20)})
mean_logged = dm.groupby("item").rating.mean()
cnt_logged = dm.groupby("item").size()
dr = pd.DataFrame([(u.group, it, r) for u in mix.train_users for it, r in zip(u.items, u.ratings)], columns=["group", "item", "rating"])
mean_uniform = dr.groupby("item").rating.mean()
x = pd.concat({"media_logs_mixto": mean_logged, "media_logs_random": mean_uniform, "n_mixto": cnt_logged}, axis=1).dropna()
print("corr(media en logs mixto, media en logs random):", round(x.media_logs_mixto.corr(x.media_logs_random), 3))
print("sesgo medio (mixto − random):", round((x.media_logs_mixto - x.media_logs_random).mean(), 3))
fig, ax = plt.subplots(figsize=(5, 4))
ax.scatter(x.media_logs_random, x.media_logs_mixto, s=6, c=np.log(x.n_mixto), cmap="viridis")
ax.plot([1, 5], [1, 5], "--k"); ax.set_xlabel("media del ítem con logs uniformes"); ax.set_ylabel("media del ítem en logs mixto")
ax.set_title("Sesgo de selección (color: log #apariciones en mixto)"); plt.tight_layout(); plt.savefig(FIG / "sesgo_seleccion.png", dpi=120); plt.show()
# concentración: ¿a qué grupos se muestra cada ítem?
share = dm.groupby(["item", "group"]).size().unstack(fill_value=0)
share = share.div(share.sum(1), axis=0)
print("fracción de apariciones del ítem en su grupo más frecuente — mixto:", share.max(1).mean().round(3), "(uniforme ≈ 0.125–0.2)")""",
]

for name, cells in [("01_exploracion.ipynb", exploracion), ("02_resultados.ipynb", resultados)]:
    nbf.write(nb(cells), HERE / name)
    print("escrito", HERE / name)
