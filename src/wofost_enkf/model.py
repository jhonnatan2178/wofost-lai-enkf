"""WOFOST 7.2 (water-limited, PCSE) set-up and ensemble construction."""
from __future__ import annotations

import copy
import datetime as dt
import os

import numpy as np
import pcse
import yaml
from pcse.base import ParameterProvider
from pcse.input import (CABOWeatherDataProvider, DummySoilDataProvider,
                        NASAPowerWeatherDataProvider, WOFOST72SiteDataProvider,
                        YAMLCropDataProvider)
from pcse.models import Wofost72_WLP_CWB

MODEL = Wofost72_WLP_CWB


def weather_provider(cfg: dict):
    """'cabo_nl1' = Wageningen 1976-1999 weather shipped with PCSE (offline);
    'nasa_power' = any site, downloaded on first use."""
    w = cfg["weather"]
    if w["source"] == "cabo_nl1":
        fpath = os.path.join(os.path.dirname(pcse.__file__), "tests", "test_data")
        return CABOWeatherDataProvider("NL1", fpath=fpath)
    if w["source"] == "nasa_power":
        return NASAPowerWeatherDataProvider(latitude=w["lat"], longitude=w["lon"])
    raise ValueError(w["source"])


def base_parameters(cfg: dict) -> ParameterProvider:
    crop = YAMLCropDataProvider(model=MODEL)  # parameters fetched from the WOFOST_crop_parameters repo
    crop.set_active_crop(cfg["crop"]["name"], cfg["crop"]["variety"])
    site = WOFOST72SiteDataProvider(WAV=cfg["site"]["WAV"])
    return ParameterProvider(cropdata=crop, soildata=DummySoilDataProvider(), sitedata=site)


def agromanagement(cfg: dict) -> list:
    c = cfg["crop"]
    return yaml.safe_load(f"""
- {c['campaign_start']}:
    CropCalendar:
        crop_name: {c['name']}
        variety_name: {c['variety']}
        crop_start_date: {c['sowing']}
        crop_start_type: sowing
        crop_end_date:
        crop_end_type: maturity
        max_duration: {c['max_duration']}
    TimedEvents: null
    StateEvents: null
""")


def build_model(params: ParameterProvider, overrides: dict, wdp, agro):
    p = copy.deepcopy(params)
    for k, v in overrides.items():
        p.set_override(k, v, check=False)
    return MODEL(p, wdp, agro)


def sample_overrides(cfg: dict, n: int, rng: np.random.Generator) -> list[dict]:
    """Prior parameter ensemble: normal draws around each parameter's prior mean."""
    out = []
    for _ in range(n):
        d = {}
        for name, spec in cfg["ensemble"]["parameters"].items():
            d[name] = max(spec["min"], rng.normal(spec["mean"], spec["sd"]))
        out.append(d)
    return out


def to_date(x) -> dt.date:
    return x if isinstance(x, dt.date) else dt.date.fromisoformat(str(x))
