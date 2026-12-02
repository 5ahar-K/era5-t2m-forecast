# 24-hour 2 m temperature forecasts over Europe from ERA5

**Question:** can a small CNN, trained on 16 years of reanalysis, forecast 2 m temperature
24 hours ahead better than persistence and climatology? And can a seed ensemble say
how uncertain each forecast is?

## Data

- **Source:** ERA5 from [WeatherBench 2](https://weatherbench2.readthedocs.io), the
  1.5° (240×121), 6-hourly Zarr store. It's open access and read straight from Google
  Cloud with xarray.
- **Region:** Europe, 35–71°N and 15°W–40°E, giving a 24 × 37 grid.
- **Variables:**
  - 2 m temperature (the target);
  - 500 hPa geopotential (large-scale flow);
  - 850 hPa temperature (lower-atmosphere air mass).
- **Split by time, never at random:**

| Split | Period |
|---|---|
| train | 2000–2015 |
| validation | 2016–2017 |
| test | 2018–2019 |

## Method

1. **Climatology.** Mean per (month, hour of day) and grid cell, computed from the
   training years only.
2. **Anomalies.** Each value minus its climatology, so the model learns departures
   from normal rather than the seasonal and daily cycles.
3. **Normalisation.** Each variable is scaled with its training-set mean and standard
   deviation.
4. **Samples.**
   - Input: anomalies of the 3 variables at t−12h, t−6h and t, giving 9 channels.
   - Target: the t2m anomaly at t+24h.
   - Samples are built per split, so none crosses a split boundary.
5. **Model.** A 5-layer CNN: 3×3 convolutions with 64 channels, then a 1×1 output
   layer. It has 153k parameters and a receptive field of about 16°.
6. **Training.**
   - MSE loss and Adam (lr 1e-3).
   - Early stopping on validation loss, with patience 5.
   - Fixed seeds and a checkpoint every epoch, so training can resume after a
     disconnect.
7. **Uncertainty.** An ensemble of 5 CNNs that differ only in random seed.
8. **Evaluation**, on the test set, latitude-weighted (cos φ):
   - RMSE;
   - anomaly correlation (ACC);
   - CRPS;
   - spread-skill ratio;
   - rank histogram.

   The baselines are:
   - **Persistence:** t2m at t+24h equals t2m at t.
   - **Climatology:** the training-period normal for the target's month and hour.

### Avoiding leakage

- **Training-only statistics.** The climatology, mean and std all come from the
  training years. `tests/test_data.py` checks that changing val/test data leaves them
  unchanged.
- **Separate datasets per split.** Each split gets its own Dataset, so a 24 h target
  never comes from a different split than its input.
- **Untouched test set.** The best epoch is chosen on validation loss; the test set is
  only used once, in `evaluate.py`.

## Results

### Full run (2018–2019 test set)

The test period is 2018–2019: 2,914 forecasts of t2m at +24h, all scores latitude-weighted.

| Forecast | RMSE (K) | ACC | CRPS (K) |
|---|---|---|---|
| Persistence | 2.244 | 0.720 | 1.547 |
| Climatology | 3.223 | n/a | 2.372 |
| CNN (single model, seed 0) | 1.604 | 0.848 | 1.134 |
| **CNN ensemble (5 members)** | **1.562** | **0.855** | **0.970** |

The ensemble's RMSE and ACC are those of the ensemble mean; its CRPS uses all members.
The spread-skill ratio is **0.29**.

**What this shows:**
- **The CNN beats both baselines clearly.** The ensemble mean's RMSE is **30% lower than
  persistence** (1.56 vs 2.24 K), and its anomaly correlation rises from 0.72 to 0.86.
- **Averaging the 5 members helps a little with accuracy, and much more with CRPS.**
  RMSE drops from 1.60 to 1.56 K, while CRPS drops from 1.13 to 0.97 K, which is 37%
  better than persistence.
- **The ensemble is badly over-confident.** A spread-skill ratio of 0.29 means its
  spread is less than a third of its actual error. The U-shaped rank histogram says the
  same thing: about 74% of the time, the truth falls outside the whole ensemble. Members
  that differ only in seed agree too closely to be a useful uncertainty estimate. See
  Limitations.
- **Errors are lowest over the sea (under 1 K) and highest over land in northern and
  eastern Europe** (2.5–3 K over Finland and northern Scandinavia). Sea surface
  temperature changes slowly. Over land, especially in winter, clear-sky nights and
  shifting cold air masses make temperature much harder to predict.
- **The zig-zag in the persistence curve is the daily cycle.** Persistence at 24 h and
  48 h copies the same time of day, so it scores much better than persistence at 12 h
  or 36 h.

| | |
|---|---|
| ![](results/full/lead_time.png) | ![](results/full/rank_histogram.png) |
| ![](results/full/rmse_map.png) | |

### Smoke test (pipeline check only)

`configs/small.yaml` trains on January–March 2015 for 2 epochs with 2 members, and
tests on January 2018 (118 forecasts). It shows the pipeline runs end to end. With
this little data, the numbers say nothing about skill.

| Forecast | RMSE (K) | ACC | CRPS (K) |
|---|---|---|---|
| Persistence | 2.504 | 0.678 | 1.789 |
| Climatology | 3.228 | n/a | 2.426 |
| CNN (single model, seed 0) | 2.389 | 0.668 | 1.767 |
| CNN ensemble (2 members) | 2.482 | 0.654 | 1.717 |

The spread-skill ratio is 0.25, so the ensemble is far too confident.

### How to read the scores

- **RMSE (K):** the typical size of the error. Lower is better.
- **ACC:** the correlation between forecast and observed anomalies. 1 is perfect and
  0 means no skill beyond climatology. It is undefined for climatology itself, whose
  anomaly is always 0.
- **CRPS (K):** RMSE's counterpart for probabilistic forecasts. It rewards an
  ensemble that is both accurate and appropriately spread. For a single forecast it
  equals the MAE, so all rows can be compared directly.
- **Spread-skill ratio:** ensemble spread divided by the ensemble-mean error. 1 means
  the spread matches the actual errors; below 1 means over-confident.
- **Rank histogram:** where the truth falls among the sorted members. Flat is
  calibrated; a U shape means too little spread.

## Limitations

- **One lead time.** The CNN only forecasts +24h. The lead-time plot shows the baselines
  from 6 to 72 h, but the model is a single point on it.
- **Seed ensembles are usually under-dispersive.** All members see the same input, so
  their spread reflects only model uncertainty, not uncertainty in the initial state.
  A spread-skill ratio below 1 is expected.
- **Coarse grid, no geography inputs.** At 1.5° resolution, with no orography or
  land–sea mask, the model can't resolve coasts or mountains. The error map shows
  where this hurts most.
- **Reanalysis isn't station data.** ERA5 is a model-based reconstruction, so the scores
  measure agreement with ERA5, not with thermometers.
- **Short test period.** Two years is a small sample. Differences of a few hundredths
  of a kelvin between models are within the noise.
- **Coarse climatology.** The month × hour climatology steps at month boundaries.
  A smoothed day-of-year climatology would be more accurate.
- **Loss and metric weighting differ.** Training uses an unweighted MSE, while the
  metrics are latitude-weighted.

## Possible next steps

- **Fix the over-confident ensemble (spread-skill 0.29).**
  - Cheapest: scale the ensemble spread by a factor fitted on the validation set
    (about 3.4 here), with no retraining.
  - Better: a model that predicts a mean and a variance, trained with a Gaussian
    negative log-likelihood loss. Or perturb each member's input, so the members
    differ by more than their seed.
- **More lead times.** Train one model per lead (6 h to 72 h), or roll the model
  forward step by step, so the model gets its own curve in the lead-time plot.
- **Stronger model.** A U-Net or dilated convolutions for a larger receptive field,
  which matters more at longer leads. Also try a latitude-weighted loss to match the
  metrics.
- **Extra inputs.** Orography, a land–sea mask, wind and humidity, so the model can
  handle coasts and mountains.
- **Smoother climatology.** A day-of-year climatology with a rolling window instead
  of month × hour.
- **Significance of the gains.** Bootstrap over days, or train more seeds, to put
  error bars on the differences between models.

## Reproduce

```bash
conda activate era5            # or: pip install -r requirements.txt
pytest                         # split, leakage and metric checks

# quick local smoke test (3 months of training data, 2 epochs, 2 members)
python -m scripts.prepare_data configs/small.yaml
python train.py --config configs/small.yaml
python evaluate.py --config configs/small.yaml     # -> results/small/
```

**The full run uses Google Colab with a GPU**, via `notebooks/colab.ipynb`. The notebook:
- mounts Google Drive;
- clones this repo;
- caches the data on Drive;
- trains the 5-member ensemble with checkpoints on Drive (re-running resumes);
- writes `results/full/`.

Copy `results/full/` back into the repo and commit it.

## Layout

| Path | Purpose |
|---|---|
| `configs/` | all settings: region, splits, model and training (`small` = local test, `full` = Colab) |
| `scripts/prepare_data.py` | downloads the European subset and caches it as NetCDF |
| `src/data.py` | loading, climatology, anomalies, normalisation (training stats only) |
| `src/dataset.py` | PyTorch Dataset: 3 past steps in, t+24h t2m anomaly out |
| `src/model.py` | the CNN |
| `src/baselines.py` | persistence and climatology forecasts |
| `src/metrics.py` | latitude-weighted RMSE, ACC, CRPS, spread-skill, rank histogram |
| `train.py` | training with early stopping, checkpoints, resume and ensemble seeds |
| `evaluate.py` | test-set scores, `metrics.md`/`.json`, plots |
| `tests/` | pytest checks |
| `notebooks/colab.ipynb` | thin Colab runner |
