"""Experimentos del TP. Ejecutar desde la raíz del repo:

    python scripts/run.py baselines                  # líneas base (val y test; random y mixto; netflix y goodreads)
    python scripts/run.py dt-val    --logs random    # barrido del retorno pedido del DT en validación
    python scripts/run.py iql-val   --logs random    # barrido τ, β, γ de IQL en validación (π y máximo de Q)
    python scripts/run.py dt-rc-test --logs random   # return conditioning en test (retorno pedido vs obtenido)
    python scripts/run.py final-test --logs random   # tabla final en test (modelos elegidos en val, 3 semillas)

Política de uso de test: los hiperparámetros (retorno pedido, τ, β, γ) se eligen
sólo con los archivos `outputs/eval/val/*`. Los comandos de test leen esas
elecciones de `outputs/eval/selection_<logs>.json` y no las modifican.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tprl import paths  # noqa: E402
from tprl.batch_eval import CONDITIONS, evaluate_grid_batch  # noqa: E402
from tprl.common import load_bundle  # noqa: E402
from tprl.dt import DTPolicy, load_dt  # noqa: E402
from tprl.iql import IQLPolicy, load_iql  # noqa: E402
from protocolo.datos import load_test  # noqa: E402
from protocolo.evaluar import write_reports  # noqa: E402
from protocolo.metricas import summarize  # noqa: E402

RUNS = paths.OUTPUTS / "runs"
EVAL = paths.OUTPUTS / "eval"
SEEDS = (0, 1, 2)                 # semillas de entrenamiento
VAL_EVAL_SEEDS = (0,)             # validación: 1 semilla de sesión (1.600 usuarios) para abaratar barridos
TEST_EVAL_SEEDS = (0, 1, 2)       # test: las 3 semillas del protocolo
COND_KEYS = ["warmup", "group_visible"]


def cond_label(warmup: int, visible: bool) -> str:
    return f"{'visible' if visible else 'oculto'}_w{warmup}"


def mean_normalized(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Media de `normalized` por usuario y luego entre usuarios (como summarize)."""
    per_user = df.groupby(["user_id", *by])["normalized"].mean().reset_index()
    return per_user.groupby(by)["normalized"].mean()


def seed_of(run: Path) -> int:
    import re
    m = re.search(r"_s(\d+)$", run.name)
    return int(m.group(1)) if m else 0


def dt_runs(logs: str) -> list[Path]:
    return [RUNS / f"dt_netflix_{logs}_s{s}" for s in SEEDS]


def iql_run(logs: str, gamma: float, tau: float, beta: float, seed: int) -> Path:
    return RUNS / f"iql_netflix_{logs}_g{gamma}_t{tau}_b{beta}_s{seed}"


def selection_path(logs: str) -> Path:
    return EVAL / f"selection_{logs}.json"


def load_selection(logs: str) -> dict:
    p = selection_path(logs)
    return json.loads(p.read_text()) if p.exists() else {}


def save_selection(logs: str, **kw) -> None:
    sel = load_selection(logs)
    sel.update(kw)
    EVAL.mkdir(parents=True, exist_ok=True)
    selection_path(logs).write_text(json.dumps(sel, indent=2))


def train_return_support(logs: str) -> dict:
    b = load_bundle("netflix", logs)
    rets = b.train_eps.ratings.sum(1)
    pct = {f"p{q}": float(np.percentile(rets, q)) for q in (10, 25, 50, 75, 90, 99)}
    return {"min": float(rets.min()), "max": float(rets.max()), "mean": float(rets.mean()), **pct}


def dt_targets(logs: str) -> list[float]:
    s = train_return_support(logs)
    inside = [s[k] for k in ("p10", "p25", "p50", "p75", "p90", "p99")]
    outside = [s["max"] + 5, 120.0]          # fuera del soporte de train
    return sorted({round(x, 1) for x in inside + [s["max"]] + outside})


# ----------------------------------------------------------------------------- comandos

def cmd_baselines(args) -> None:
    py, tp = sys.executable, str(paths.TP_DIR)
    env_cmd = [py, "-m", "protocolo.evaluar"]
    jobs = [
        ("netflix", "random", "val"), ("netflix", "mixto", "val"),
        ("netflix", "random", "test"), ("netflix", "mixto", "test"),
        ("goodreads", "random", "test"), ("goodreads", "mixto", "test"),
    ]
    for dataset, logs, split in jobs:
        out = paths.OUTPUTS / "baselines" / f"{dataset}_{logs}_{split}"
        if (out / "resumen.csv").exists():
            print("ya existe", out)
            continue
        print(">>", dataset, logs, split, flush=True)
        # cwd = raíz de este repo: la caché de logs queda en outputs/logs (la misma que usa tprl)
        subprocess.run([*env_cmd, "--dataset", dataset, "--logs", logs, "--split", split, "--output", str(out)],
                       cwd=ROOT, check=True, env={**__import__("os").environ, "PYTHONPATH": tp})


def cmd_dt_val(args) -> None:
    b = load_bundle("netflix", args.logs)
    targets = dt_targets(args.logs)
    out = EVAL / "val" / f"dt_targets_{args.logs}.csv"
    frames = []
    for run in dt_runs(args.logs):
        model = load_dt(run)
        facs = {f"dt_R{t}": (lambda t=t: DTPolicy(model, t)) for t in targets}
        df = evaluate_grid_batch(facs, b.val_users, b.n_items, seeds=VAL_EVAL_SEEDS)
        frames.append(df.assign(train_seed=seed_of(run)))
        print("evaluado", run.name, flush=True)
    res = pd.concat(frames, ignore_index=True)
    res["target"] = res.policy.str.removeprefix("dt_R").astype(float)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    by_seed = res.groupby(["train_seed", "target", *COND_KEYS]).apply(
        lambda d: d.groupby("user_id")["normalized"].mean().mean(), include_groups=False).rename("normalized")
    table = by_seed.groupby(["target", *COND_KEYS]).mean().unstack(COND_KEYS)
    table["promedio"] = table.mean(1)
    print(table.round(3))
    best = float(table["promedio"].idxmax())
    save_selection(args.logs, dt_target=best, dt_support=train_return_support(args.logs))
    print("retorno pedido elegido en val:", best)


def cmd_iql_val(args) -> None:
    b = load_bundle("netflix", args.logs)
    grid = [(g, t, be) for g in (0.0, 0.9) for t in (0.7, 0.9) for be in (3.0, 10.0)]
    if args.logs != "random":     # con mixto se reutiliza la configuración elegida con random
        sel = load_selection("random")["iql"]
        grid = [(sel["gamma"], sel["tau"], sel["beta"])]
    frames = []
    for g, t, be in grid:
        run = iql_run(args.logs, g, t, be, 0)
        if not (run / "checkpoint.pt").exists():
            print("falta", run)
            continue
        model = load_iql(run)
        facs = {"pi": lambda: IQLPolicy(model, "pi"), "q": lambda: IQLPolicy(model, "q")}
        df = evaluate_grid_batch(facs, b.val_users, b.n_items, seeds=VAL_EVAL_SEEDS)
        frames.append(df.assign(gamma=g, tau=t, beta=be))
        print("evaluado", run.name, flush=True)
    res = pd.concat(frames, ignore_index=True)
    out = EVAL / "val" / f"iql_grid_{args.logs}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    table = mean_normalized(res, ["gamma", "tau", "beta", "policy", *COND_KEYS]).unstack(COND_KEYS)
    table["promedio"] = table.mean(1)
    print(table.round(3))
    if args.logs == "random":
        pi = table.xs("pi", level="policy")["promedio"]
        keys = ["gamma", "tau", "beta"]
        sel = {"iql": dict(zip(keys, map(float, pi.idxmax())))}
        for g, name in ((0.0, "iql_gamma0"), (0.9, "iql_gamma09")):
            if g in pi.index.get_level_values("gamma"):
                sel[name] = dict(zip(keys, map(float, pi.xs(g, level="gamma", drop_level=False).idxmax())))
        save_selection("random", **sel)
        print("IQL elegido en val (π):", sel)


def cmd_dt_rc_test(args) -> None:
    test = load_test("netflix")
    targets = dt_targets(args.logs)
    frames = []
    for run in dt_runs(args.logs):
        model = load_dt(run)
        facs = {f"dt_R{t}": (lambda t=t: DTPolicy(model, t)) for t in targets}
        df = evaluate_grid_batch(facs, test, 752, seeds=(0,))
        frames.append(df.assign(train_seed=seed_of(run)))
        print("evaluado", run.name, flush=True)
    res = pd.concat(frames, ignore_index=True)
    res["target"] = res.policy.str.removeprefix("dt_R").astype(float)
    out = EVAL / "test" / f"dt_rc_{args.logs}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    print(res.groupby(["target", *COND_KEYS])["full_return"].mean().unstack(COND_KEYS).round(1))


def final_models(logs: str) -> dict[str, list[tuple[int, callable]]]:
    sel = load_selection(logs)
    target = sel["dt_target"]
    iql_cfg = load_selection("random")["iql"]
    models: dict[str, list] = {f"DT (R̂={target:g})": [], "IQL π": [], "IQL máx Q": []}
    for s, run in zip(SEEDS, dt_runs(logs)):
        m = load_dt(run)
        models[f"DT (R̂={target:g})"].append((s, lambda m=m: DTPolicy(m, target)))
    for s in SEEDS:
        m = load_iql(iql_run(logs, iql_cfg["gamma"], iql_cfg["tau"], iql_cfg["beta"], s))
        models["IQL π"].append((s, lambda m=m: IQLPolicy(m, "pi")))
        models["IQL máx Q"].append((s, lambda m=m: IQLPolicy(m, "q")))
    if logs == "random":   # comparación γ = 0 frente a γ > 0 (la otra γ, con su mejor τ, β en val)
        other = sel["iql_gamma0"] if iql_cfg["gamma"] > 0 else sel["iql_gamma09"]
        tag = f"γ={other['gamma']:g}"
        models[f"IQL π ({tag})"], models[f"IQL máx Q ({tag})"] = [], []
        for s in SEEDS:
            m = load_iql(iql_run(logs, other["gamma"], other["tau"], other["beta"], s))
            models[f"IQL π ({tag})"].append((s, lambda m=m: IQLPolicy(m, "pi")))
            models[f"IQL máx Q ({tag})"].append((s, lambda m=m: IQLPolicy(m, "q")))
    return models


def cmd_final_test(args) -> None:
    test = load_test("netflix")
    out_dir = EVAL / "test" / f"final_{args.logs}"
    for name, seeded in final_models(args.logs).items():
        for seed, make in seeded:
            d = out_dir / f"{name}__s{seed}".replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
            if (d / "sesiones.csv").exists():
                continue
            df = evaluate_grid_batch({name: make}, test, 752, seeds=TEST_EVAL_SEEDS)
            write_reports(df.assign(train_seed=seed), d)
            print("evaluado", name, seed, flush=True)
    build_table(args.logs)


def build_table(logs: str) -> pd.DataFrame:
    """Tabla final: media entre semillas de entrenamiento, desvío entre semillas e IC 95 % por usuario."""
    rows = []
    base = pd.read_csv(paths.OUTPUTS / "baselines" / f"netflix_{logs}_test" / "sesiones.csv")
    for (pol, w, v), d in base.groupby(["policy", *COND_KEYS]):
        s = summarize(d)
        rows.append(dict(policy=pol, warmup=w, group_visible=v, mean=s[("normalized", "mean")].iloc[0],
                         sd_seeds=np.nan, ci95=s[("normalized", "ci95")].iloc[0], n_seeds=1,
                         hit_rate=s[("hit_rate", "mean")].iloc[0], ndcg10=s[("ndcg@10", "mean")].iloc[0]))
    for f in sorted((EVAL / "test" / f"final_{logs}").glob("*/sesiones.csv")):
        df = pd.read_csv(f)
        for (pol, w, v), d in df.groupby(["policy", *COND_KEYS]):
            s = summarize(d)
            rows.append(dict(policy=pol, warmup=w, group_visible=v, train_seed=int(d.train_seed.iloc[0]),
                             mean=s[("normalized", "mean")].iloc[0], ci95=s[("normalized", "ci95")].iloc[0],
                             hit_rate=s[("hit_rate", "mean")].iloc[0], ndcg10=s[("ndcg@10", "mean")].iloc[0]))
    raw = pd.DataFrame(rows)
    agg = raw.groupby(["policy", *COND_KEYS], sort=False).agg(
        mean=("mean", "mean"), sd_seeds=("mean", "std"), ci95=("ci95", "mean"),
        hit_rate=("hit_rate", "mean"), ndcg10=("ndcg10", "mean"), n_seeds=("mean", "size")).reset_index()
    agg.loc[agg.n_seeds == 1, "sd_seeds"] = np.nan
    agg.to_csv(EVAL / "test" / f"tabla_final_{logs}.csv", index=False)
    pretty = agg.assign(cond=[cond_label(w, v) for w, v in zip(agg.warmup, agg.group_visible)])
    cell = pretty.apply(lambda r: f"{r['mean']:.3f}" + ("" if np.isnan(r.sd_seeds) else f" ± {r.sd_seeds:.3f}")
                        + f" [IC {r.ci95:.3f}]", axis=1)
    wide = pretty.assign(cell=cell).pivot(index="policy", columns="cond", values="cell")
    wide = wide[["visible_w0", "oculto_w0", "visible_w5", "oculto_w5"]]
    print(wide.to_string())
    (EVAL / "test" / f"tabla_final_{logs}.md").write_text(wide.to_markdown() if hasattr(wide, "to_markdown")
                                                         else wide.to_string(), encoding="utf-8")
    return agg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["baselines", "dt-val", "iql-val", "dt-rc-test", "final-test", "table"])
    p.add_argument("--logs", default="random", choices=["random", "mixto"])
    a = p.parse_args()
    {"baselines": cmd_baselines, "dt-val": cmd_dt_val, "iql-val": cmd_iql_val, "dt-rc-test": cmd_dt_rc_test,
     "final-test": cmd_final_test, "table": lambda a: build_table(a.logs)}[a.cmd](a)


if __name__ == "__main__":
    main()
