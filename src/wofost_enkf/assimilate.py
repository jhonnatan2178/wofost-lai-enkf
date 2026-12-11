"""Run a WOFOST ensemble with or without EnKF assimilation of LAI observations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .enkf import enkf_analysis, es_mda_update
from .model import agromanagement, base_parameters, build_model, to_date, weather_provider

STATE = ["LAI"]  # assimilated state; add "SM" with soil-moisture observations


def run_ensemble(cfg: dict, overrides: list[dict], obs: pd.DataFrame | None,
                 rng: np.random.Generator) -> dict:
    """obs: columns date, lai, lai_sd (None = open loop).

    Returns {"daily": long DataFrame (member, day, LAI, TAGP, TWSO, DVS),
             "summary": DataFrame of end-of-season values per member,
             "updates": list of analysis diagnostics}.
    """
    params, wdp, agro = base_parameters(cfg), weather_provider(cfg), agromanagement(cfg)
    members = [build_model(params, o, wdp, agro) for o in overrides]
    updates = []

    if obs is not None and len(obs):
        H = np.eye(len(STATE))[:1]  # observe LAI only
        for row in obs.sort_values("date").itertuples():
            day = to_date(row.date)
            for m in members:
                m.run_till(day)
            X = np.array([[m.get_variable(v) for v in STATE] for m in members], dtype=float)
            if np.isnan(X).any():  # crop not emerged yet in some members: nothing to update
                continue
            R = np.array([[row.lai_sd ** 2]])
            Xa = enkf_analysis(X, np.array([row.lai]), R, H, rng)
            Xa[:, 0] = np.clip(Xa[:, 0], 0.0, None)
            for m, xa in zip(members, Xa):
                for v, val in zip(STATE, xa):
                    m.set_variable(v, float(val))
            updates.append({"date": day, "obs": row.lai, "prior_mean": X[:, 0].mean(),
                            "prior_sd": X[:, 0].std(ddof=1), "post_mean": Xa[:, 0].mean(),
                            "post_sd": Xa[:, 0].std(ddof=1)})

    daily, summary = [], []
    for i, m in enumerate(members):
        m.run_till_terminate()
        d = pd.DataFrame(m.get_output())[["day", "LAI", "TAGP", "TWSO", "DVS"]]
        d.insert(0, "member", i)
        daily.append(d)
        s = m.get_summary_output()[0]
        summary.append({"member": i, "TAGP": s["TAGP"], "TWSO": s["TWSO"], "LAIMAX": s["LAIMAX"],
                        **overrides[i]})
    return {"daily": pd.concat(daily, ignore_index=True), "summary": pd.DataFrame(summary),
            "updates": pd.DataFrame(updates)}


def run_es_mda(cfg: dict, overrides: list[dict], obs: pd.DataFrame,
               rng: np.random.Generator, n_iter: int = 4) -> dict:
    """Calibrate the uncertain parameters against the whole LAI season with ES-MDA,
    then rerun the ensemble with the posterior parameters.

    Unlike the sequential EnKF, which corrects the LAI state but leaves wrong
    parameters (e.g. leaf life span) to keep driving the model after the last
    observation, this corrects the parameters themselves.
    """
    names = list(cfg["ensemble"]["parameters"])
    mins = np.array([cfg["ensemble"]["parameters"][n]["min"] for n in names])
    theta = np.array([[o[n] for n in names] for o in overrides], dtype=float)
    obs = obs.sort_values("date")
    y = obs["lai"].to_numpy()
    R = np.diag(obs["lai_sd"].to_numpy() ** 2)
    obs_days = [to_date(d) for d in obs["date"]]
    params, wdp, agro = base_parameters(cfg), weather_provider(cfg), agromanagement(cfg)

    def predict(th):
        D = np.zeros((len(th), len(obs_days)))
        for i, row in enumerate(th):
            m = build_model(params, dict(zip(names, row)), wdp, agro)
            m.run_till_terminate()
            lai = pd.DataFrame(m.get_output()).set_index("day")["LAI"]
            D[i] = lai.reindex(obs_days).fillna(0.0).to_numpy()
        return D

    history = [theta.mean(axis=0)]
    for _ in range(n_iter):
        theta = es_mda_update(theta, predict(theta), y, R, alpha=float(n_iter), rng=rng)
        theta = np.maximum(theta, mins)
        history.append(theta.mean(axis=0))

    posterior = [dict(zip(names, row)) for row in theta]
    run = run_ensemble(cfg, posterior, None, rng)
    run["parameter_history"] = pd.DataFrame(history, columns=names).rename_axis("iteration").reset_index()
    return run


def load_observations(path: str) -> pd.DataFrame:
    """CSV with columns date (YYYY-MM-DD), lai, lai_sd, e.g. Sentinel-2 LAI over one field."""
    df = pd.read_csv(path, parse_dates=["date"])
    missing = {"date", "lai", "lai_sd"} - set(df.columns)
    if missing:
        raise ValueError(f"observation file is missing columns: {missing}")
    return df.dropna(subset=["lai", "lai_sd"])
