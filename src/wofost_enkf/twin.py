"""Synthetic twin experiment: does assimilating LAI pull a biased ensemble toward the truth?

1. Run WOFOST with "true" parameters -> truth trajectory.
2. Sample noisy, cloud-gapped LAI observations from the truth on a Sentinel-2-like revisit.
3. Run the prior ensemble twice: open loop (no data) and EnKF (assimilating the observations).
4. Compare end-of-season biomass (TAGP) and grain yield (TWSO) against the truth.

    python -m wofost_enkf.twin --config configs/winter_wheat_nl.yaml --out outputs/twin
    python -m wofost_enkf.twin --config ... --obs data/s2_lai_field.csv   # real observations, no truth
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .assimilate import load_observations, run_ensemble, run_es_mda
from .model import sample_overrides, to_date


def synthetic_observations(truth_daily: pd.DataFrame, cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    o = cfg["observations"]
    start, end = to_date(o["start"]), to_date(o["end"])
    t = truth_daily.set_index("day")["LAI"]
    rows = []
    day = start
    while day <= end:
        if rng.random() > o["cloud_fraction"] and day in t.index and pd.notna(t[day]):
            sd = o["rel_sd"] * t[day] + o["abs_sd"]
            rows.append({"date": pd.Timestamp(day), "lai": max(0.0, t[day] + rng.normal(0, sd)),
                         "lai_sd": sd, "lai_true": t[day]})
        day += dt.timedelta(days=o["revisit_days"])
    return pd.DataFrame(rows)


def summarise(run: dict, truth: dict | None) -> dict:
    s = run["summary"]
    out = {}
    for v in ["TAGP", "TWSO"]:
        out[v] = {"mean": float(s[v].mean()), "sd": float(s[v].std(ddof=1))}
        if truth:
            out[v]["error"] = out[v]["mean"] - truth[v]
            out[v]["abs_error_pct"] = 100 * abs(out[v]["error"]) / truth[v]
    return out


def plot(runs: list[tuple[dict, str, str]], obs: pd.DataFrame, truth_daily: pd.DataFrame | None, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
    for ax, var in zip(axes, ["LAI", "TWSO"]):
        for run, color, label in runs:
            d = run["daily"].pivot(index="day", columns="member", values=var)
            ax.fill_between(d.index, d.quantile(0.05, axis=1), d.quantile(0.95, axis=1), color=color, alpha=0.25, lw=0)
            ax.plot(d.index, d.mean(axis=1), color=color, lw=1.8, label=f"{label} mean (5-95%)")
        if truth_daily is not None:
            ax.plot(truth_daily["day"], truth_daily[var], color="black", lw=1.4, ls="--", label="Truth")
        if var == "LAI":
            ax.errorbar(obs["date"], obs["lai"], yerr=obs["lai_sd"], fmt="o", ms=3.5, color="#c0392b",
                        elinewidth=0.8, label="LAI observations")
        ax.set_title({"LAI": "Leaf area index (m²/m²)", "TWSO": "Grain dry weight (kg/ha)"}[var], loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        if len(obs):
            ax.set_xlim(left=pd.Timestamp(obs["date"].min()) - pd.Timedelta(days=30))
    axes[0].legend(frameon=False, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--obs", type=Path, help="real LAI observations; omit for the twin experiment")
    ap.add_argument("--out", type=Path, default=Path("outputs/twin"))
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    rng = np.random.default_rng(cfg["ensemble"]["seed"])
    a.out.mkdir(parents=True, exist_ok=True)

    truth_daily, truth = None, None
    if a.obs:
        obs = load_observations(a.obs)
    else:
        t = run_ensemble(cfg, [cfg["truth"]], None, rng)
        truth_daily = t["daily"]
        truth = {k: float(t["summary"][k].iloc[0]) for k in ["TAGP", "TWSO"]}
        obs = synthetic_observations(truth_daily, cfg, rng)
        obs.to_csv(a.out / "synthetic_obs.csv", index=False)

    overrides = sample_overrides(cfg, cfg["ensemble"]["size"], rng)
    ol = run_ensemble(cfg, overrides, None, rng)
    da = run_ensemble(cfg, overrides, obs, rng)   # same prior members, so the difference is the data
    es = run_es_mda(cfg, overrides, obs, rng, n_iter=cfg["ensemble"].get("es_mda_iterations", 4))

    names = list(cfg["ensemble"]["parameters"])
    result = {"truth": truth, "open_loop": summarise(ol, truth), "enkf_state": summarise(da, truth),
              "es_mda_parameters": summarise(es, truth),
              "parameters": {n: {"prior_mean": float(np.mean([o[n] for o in overrides])),
                                 "posterior_mean": float(es["summary"][n].mean()),
                                 "posterior_sd": float(es["summary"][n].std(ddof=1)),
                                 "truth": cfg["truth"].get(n) if not a.obs else None} for n in names},
              "n_observations": int(len(obs)), "ensemble_size": len(overrides)}
    (a.out / "results.json").write_text(json.dumps(result, indent=2))
    da["updates"].to_csv(a.out / "enkf_updates.csv", index=False)
    es["parameter_history"].to_csv(a.out / "es_mda_parameter_history.csv", index=False)
    plot([(ol, "#9aa3ad", "Open loop"), (da, "#1f6fb2", "EnKF (LAI state)"),
          (es, "#d98c1f", "ES-MDA (parameters)")], obs, truth_daily, a.out / "twin_experiment.png")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
