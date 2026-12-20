"""Repeat the twin experiment over many seeds and cloud scenarios; summarise the yield error.

A single twin run is one random draw of prior parameters, observation noise and cloud gaps.
This script reruns it for N seeds per scenario and reports the median and spread of the
error per method, so the conclusion does not rest on one lucky (or unlucky) realisation.

    python -m wofost_enkf.multiseed --configs configs/winter_wheat_nl.yaml configs/winter_wheat_nl_cloudy.yaml \
        --seeds 30 --workers 4 --out outputs/multiseed
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .assimilate import run_ensemble, run_es_mda
from .model import sample_overrides
from .twin import synthetic_observations

METHODS = {"open_loop": "Open loop", "enkf_state": "EnKF (LAI state)", "es_mda": "ES-MDA (parameters)"}


def one_run(cfg: dict, scenario: str, seed: int, ensemble_size: int | None) -> list[dict]:
    cfg = copy.deepcopy(cfg)
    cfg["ensemble"]["seed"] = seed
    if ensemble_size:
        cfg["ensemble"]["size"] = ensemble_size
    rng = np.random.default_rng(seed)

    t = run_ensemble(cfg, [cfg["truth"]], None, rng)
    truth = {k: float(t["summary"][k].iloc[0]) for k in ["TAGP", "TWSO"]}
    obs = synthetic_observations(t["daily"], cfg, rng)
    overrides = sample_overrides(cfg, cfg["ensemble"]["size"], rng)

    runs = {
        "open_loop": run_ensemble(cfg, overrides, None, rng),
        "enkf_state": run_ensemble(cfg, overrides, obs, rng),
        "es_mda": run_es_mda(cfg, overrides, obs, rng, n_iter=cfg["ensemble"].get("es_mda_iterations", 4)),
    }
    rows = []
    for method, run in runs.items():
        s = run["summary"]
        row = {"scenario": scenario, "seed": seed, "method": method, "n_obs": len(obs),
               "n_obs_after_jun15": int((obs["date"] >= f"{pd.Timestamp(obs['date'].min()).year}-06-15").sum())}
        for v in ["TAGP", "TWSO"]:
            row[f"{v}_err_pct"] = 100 * (s[v].mean() - truth[v]) / truth[v]
        if method == "es_mda":
            for p in cfg["ensemble"]["parameters"]:
                row[f"{p}_post"] = float(s[p].mean())
                row[f"{p}_truth"] = cfg["truth"].get(p)
        rows.append(row)
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.assign(abs_err=df["TWSO_err_pct"].abs()).groupby(["scenario", "method"])
    out = g.agg(n=("seed", "size"),
                median_abs_err_pct=("abs_err", "median"),
                p25=("abs_err", lambda x: x.quantile(0.25)),
                p75=("abs_err", lambda x: x.quantile(0.75)),
                median_bias_pct=("TWSO_err_pct", "median"))
    # Share of seeds where the method beat the open loop (paired by seed)
    ol = df[df.method == "open_loop"].set_index(["scenario", "seed"])["TWSO_err_pct"].abs()
    wins = {}
    for (sc, m), gg in df.groupby(["scenario", "method"]):
        e = gg.set_index(["scenario", "seed"])["TWSO_err_pct"].abs()
        wins[(sc, m)] = float((e < ol.reindex(e.index)).mean()) if m != "open_loop" else np.nan
    out["share_better_than_open_loop"] = pd.Series(wins)
    return out.round(2).reset_index()


def plot(df: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenarios = list(dict.fromkeys(df["scenario"]))
    colors = {"open_loop": "#9aa3ad", "enkf_state": "#1f6fb2", "es_mda": "#d98c1f"}
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5.2 * len(scenarios), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, sc in zip(axes, scenarios):
        d = df[df.scenario == sc]
        data = [d[d.method == m]["TWSO_err_pct"].to_numpy() for m in METHODS]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False)
        for patch, m in zip(bp["boxes"], METHODS):
            patch.set_facecolor(colors[m]); patch.set_alpha(0.35); patch.set_edgecolor(colors[m])
        for i, (m, vals) in enumerate(zip(METHODS, data), start=1):
            jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(vals))
            ax.scatter(i + jitter, vals, s=10, color=colors[m], alpha=0.8, zorder=3)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(1, len(METHODS) + 1), list(METHODS.values()), fontsize=8)
        ax.set_title(sc, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Grain yield error vs truth (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ensemble-size", type=int, default=None, help="override for quick tests")
    ap.add_argument("--out", type=Path, default=Path("outputs/multiseed"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    jobs = []
    for c in a.configs:
        cfg = yaml.safe_load(c.read_text())
        scenario = f"{int(100 * cfg['observations']['cloud_fraction'])}% cloud loss"
        jobs += [(cfg, scenario, s, a.ensemble_size) for s in range(a.first_seed, a.first_seed + a.seeds)]

    rows, done = [], 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futures = [ex.submit(one_run, *j) for j in jobs]
        for f in as_completed(futures):
            rows += f.result()
            done += 1
            print(f"{done}/{len(jobs)} runs done", flush=True)
            pd.DataFrame(rows).to_csv(a.out / "runs.csv", index=False)  # checkpoint as it goes

    df = pd.DataFrame(rows).sort_values(["scenario", "seed", "method"])
    df.to_csv(a.out / "runs.csv", index=False)
    s = summarise(df)
    s.to_csv(a.out / "summary.csv", index=False)
    plot(df, a.out / "multiseed_yield_error.png")
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
