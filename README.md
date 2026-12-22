# wofost-lai-enkf

Assimilating leaf area index (LAI) into the WOFOST crop growth model, with two ensemble methods:

- **EnKF (state):** a sequential ensemble Kalman filter that corrects the simulated LAI at each observation date.
- **ES-MDA (parameters):** an ensemble smoother with multiple data assimilation (Emerick & Reynolds, 2013) that calibrates uncertain crop and soil parameters against the whole LAI season, then reruns the model.

The question: when the model's parameters are wrong, does correcting the state fix the yield, or do you need to correct the parameters? And what does the satellite observation record need to contain for the parameters to be identifiable?

## Quick start

Tested with Python 3.12.

```bash
pip install -e ".[dev]"
pytest -m "not integration"                                       # filter maths, no WOFOST
pytest -m integration                                             # runs WOFOST (downloads crop parameters once)
python -m wofost_enkf.twin --config configs/winter_wheat_nl.yaml --out outputs/twin
```

Weather defaults to the Wageningen 1976–1999 record that ships with PCSE, so the twin experiment runs offline. Runtime is about 80 s on a laptop for 50 members.

## Twin experiment design

| | Setting |
|---|---|
| Model | WOFOST 7.2, water-limited (PCSE `Wofost72_WLP_CWB`), winter wheat `Winter_wheat_102` |
| Season | Sown 15 Oct 1985, Wageningen (NL) weather |
| Uncertain parameters | TDWI (initial dry weight), SPAN (leaf life span), WAV (initial soil water) |
| Truth | TDWI 80, SPAN 26, WAV 4 (deliberately away from the prior) |
| Prior ensemble | 50 members; TDWI 50 ± 15, SPAN 31.3 ± 3, WAV 10 ± 4 |
| Observations | Sentinel-2-like LAI every 5 days, 1 Apr – 31 Jul, error 0.15·LAI + 0.2, random cloud loss |

## Results over 30 runs

One twin run is a single draw of prior parameters, observation noise and cloud gaps, so the experiment is repeated for 30 seeds under each cloud scenario. The table gives the absolute error in grain dry weight (TWSO) against the truth: the median, with the 25th to 75th percentile in brackets.

| Scenario | Open loop | EnKF (state) | ES-MDA (parameters) | ES-MDA beats open loop |
|---|---|---|---|---|
| 40% cloud loss | 9.6% (8.5–10.4) | 9.0% (6.8–9.9) | **2.5% (1.2–3.6)** | 90% of runs |
| 60% cloud loss | 9.3% (8.4–10.2) | 8.4% (7.3–11.2) | **2.7% (1.2–4.2)** | 83% of runs |

![Grain yield error over 30 runs per scenario](outputs/multiseed/multiseed_yield_error.png)

- **Correcting the state is not enough.** The EnKF beats the open loop in only 57% of runs, and the median error barely moves.
- **Correcting the parameters usually is.** ES-MDA cuts the median error to under 3% in both scenarios.
- **It can still fail.** In 4 of 30 runs (40% cloud) and 5 of 30 (60% cloud), the ES-MDA error is above 9%, with a maximum of about 15%.
- **Initial soil water (WAV) is not identified.** Its posterior stays near the prior mean of 10, against a truth of 4.

These are synthetic experiments. They have not yet been tested against real Sentinel-2 LAI or measured yield.

To reproduce them:

```bash
python -m wofost_enkf.multiseed --configs configs/winter_wheat_nl.yaml configs/winter_wheat_nl_cloudy.yaml --seeds 30 --workers 4 --out outputs/multiseed
```

## One run in detail (seed 42)

End-of-season grain dry weight (TWSO) error against the truth (8,283 kg/ha):

| Scenario | LAI obs | Open loop | EnKF (state) | ES-MDA (parameters) | SPAN posterior (truth 26) |
|---|---|---|---|---|---|
| 40% cloud loss | 19 | +757 kg/ha (9.1%) | +562 (6.8%) | **−100 (1.2%)** | 25.9 ± 0.8 |
| 60% cloud loss | 12 | +769 (9.3%) | +1,113 (13.4%) | +1,171 (14.1%) | 31.6 ± 2.3 (not identified) |

![Twin experiment](outputs/twin/twin_experiment.png)

This run shows how each method succeeds or fails:

1. **State updates do not fix parameter error.** The EnKF pulls LAI onto the observations, but after the last observation the wrong leaf life span keeps driving the model and senescence comes too late. With few observations it can even make the yield worse.
2. **Parameter estimation works when the data constrain the parameter.** With senescence-phase observations (40% cloud), ES-MDA recovers SPAN almost exactly and cuts the yield error from 9.1% to 1.2%.
3. **Identifiability depends on what the satellite sees.** In the cloudier season only two observations fall after mid-June, SPAN is not identified, and neither method helps. This is one of the failures counted above, not the typical result at 60% cloud loss. Initial soil water (WAV) is not identified in either case: LAI carries little information about it in a wet Dutch spring.

Quote the 30-run results above, not this single run.

## Using real Sentinel-2 LAI

`python -m wofost_enkf.twin --config <your config> --obs data/field_lai.csv`

The CSV needs `date, lai, lai_sd` for one field. Options to produce it:
- SNAP Biophysical Processor (S2 L2A → LAI), averaged over the field polygon.
- The biophysical-parameter services available through openEO on the Copernicus Data Space Ecosystem; check the current process name in the CDSE openEO marketplace before use.

For a real field, switch the weather to `source: nasa_power` with the field's lat/lon and set the sowing date and variety. Validate against measured yield (for example, combine-harvester or field-trial data).

## To do

- [x] Repeat the twin experiment over 30 seeds and both cloud scenarios; report the median and spread of the yield error
- [ ] Add soil moisture (Sentinel-1 or SMAP) as a second observed state for WAV
- [ ] Apply to one real winter wheat field with Sentinel-2 LAI and measured yield
- [ ] Compare with a hybrid approach: WOFOST outputs as features in the regional yield model ([eo-yield-transfer](https://github.com/jhonnatan2178/eo-yield-transfer))

## Structure

```
src/wofost_enkf/enkf.py        EnKF analysis step and ES-MDA parameter update (model-agnostic)
src/wofost_enkf/model.py       WOFOST set-up, weather, parameter ensembles
src/wofost_enkf/assimilate.py  open-loop, EnKF and ES-MDA ensemble runs
src/wofost_enkf/twin.py        twin experiment, real-observation mode, figures
src/wofost_enkf/multiseed.py   repeats the twin experiment over many seeds and summarises the error
configs/                       experiment settings
tests/                         filter maths against analytic solutions; WOFOST integration test
```

## References

- de Wit, A. J. W., & van Diepen, C. A. (2007). Crop model data assimilation with the Ensemble Kalman filter for improving regional crop yield forecasts. *Agricultural and Forest Meteorology*, 146, 38–56.
- Emerick, A. A., & Reynolds, A. C. (2013). Ensemble smoother with multiple data assimilation. *Computers & Geosciences*, 55, 3–15.
- PCSE documentation: https://pcse.readthedocs.io
