# Eye–head fixation detection for wearable eye tracking

Code for the paper

> Jhang, S.-S., Kwon, J.-Y., Yoo, D.-H., Lee, W.-H., & Park, H.-G. (in preparation). *Reproducing a commercial
> fixation filter is not detecting fixations: Eye–head sensor fusion and external validation for wearable eye
> tracking.* Manuscript submitted to *Behavior Research Methods*.

Head-worn eye trackers measure gaze relative to the head. This repository contains:

- **Axis mapping from task data**: recovers the unknown gyroscope-to-gaze axis mapping (24 signed permutations)
  and lag of a head-worn tracker through the vestibulo-ocular reflex (`eyehead_v52.calibrate`).
- **Head-aware fixation detectors**: head-rotation-compensated I-VT and an eye–head extended Kalman filter
  (EKF) that uses the gyroscope as a control input (`added_analysis.ekf_world`).
- **Physics-informed sequence network**: a CNN-BiLSTM with a loss that penalises fixation labels on fast
  world-referenced gaze (`added_analysis.train_seq`, `lam > 0`).
- **One scoring rule for all references**: binary Cohen's κ against commercial labels (R), synthetic truth
  (A<sub>s</sub>) and human labels in the public Gaze-in-Wild data (A<sub>e</sub>) (`unified_eval.score_unified`),
  plus kinematic consistency, robustness and participant-level statistics.
- **External validation pipeline** for Gaze-in-Wild (`giw_validation.py`).

## Data

The field recordings (Tobii Pro Glasses 3, machine setup) contain personal information of the participants and
are **not** included. They are available from the corresponding author on reasonable request for research
purposes. To make the code checkable without them:

- `00_synthetic_demo.ipynb` runs end to end on simulated head motion and recordings with known labels.
- The external validation (`05_giw_validation.ipynb`) uses only public data: Gaze-in-Wild,
  [LabelData](https://doi.org/10.6084/m9.figshare.11673696) and
  [ProcessData_cleaned](https://doi.org/10.6084/m9.figshare.11673717) (CC BY 4.0). Unzip both into one folder
  (`data/GIW/11673696`, `data/GIW/11673717`) or set `EYE_GIW_ROOT`.

Trained model weights are not included.

## Installation

```
python -m venv .venv            # or: conda create -n eyehead python=3.11
pip install -r requirements.txt
# optional: PyTorch (networks) and I2MC (official I2MC detector)
```

Developed with Python 3.11 on Windows; the demo notebook also runs on Python 3.13 on Linux.

## Quick start

```
jupyter lab 00_synthetic_demo.ipynb
```

The demo simulates head rotation, hides a signed axis permutation and a lag in the "device" gyroscope, recovers
both from the data, and scores the detectors against the known truth.

## Notebooks and order

| Notebook | Needs | Produces |
|---|---|---|
| `00_synthetic_demo.ipynb` | nothing | demo only |
| `01_prolab_benchmark.ipynb` | field recordings, Pro Lab exports | reproduction of the Pro Lab filter (R) |
| `02_eye_head_mapping.ipynb` | field recordings | cache, axis mapping (`results/v52_mapping.csv`) |
| `03_added_analysis.ipynb` | outputs of 01–02 | earlier comparison (kept for continuity) |
| `04_cnc_synthetic_unified.ipynb` | outputs of 02, Pro Lab exports | R, A<sub>s</sub>, robustness, CNC-trained models |
| `05_giw_validation.ipynb` | Gaze-in-Wild; models from 04 (optional) | A<sub>e</sub>, paired tests, mapping recovery, final table |

`05` runs the rule-based and EKF detectors without the models from `04`; the learned detectors need them.
Each notebook has a `QUICK = True` switch for a fast code check (results not meaningful).
Some notebook text is in Korean.

## Running on your own field data

Paths are set in the first cell of each notebook and can be overridden with environment variables
(`EYE_RAW_ROOT`, `EYE_EXPORT_DIR`, `EYE_CACHE_DIR`, `EYE_GIW_ROOT`, ...). Recordings are referred to by anonymous
IDs (O1-T1, ...). The link between IDs and raw folders or Pro Lab export files is read from a local JSON file
that is **not** part of the repository: copy `recordings_template.json` to `recordings_local.json` (ignored by
git) or set `EYE_RECORDING_MAP` to its path.

## Modules

| File | Contents |
|---|---|
| `prolab_bench.py` | Tobii Pro Glasses 3 reader, velocity estimators, Tobii-style I-VT, Kalman–RTS, learned baselines |
| `eyehead_v52.py` | gyroscope bias, eye–head pairs, signed permutations, VOR-based mapping calibration, kinematics |
| `added_analysis.py` | literature detectors (I-DT, I-HMM, I-KF, adaptive KF, I2MC), world-referenced speed, EKF, synthetic generator, sequence networks |
| `unified_eval.py` | unified scoring, detector lists, P metrics, noise and data-loss tests, statistics |
| `giw_validation.py` | Gaze-in-Wild loading (50 Hz, quaternions to head rate), label schemes, retraining, mapping recovery |

## License

Code: MIT (see `LICENSE`). Gaze-in-Wild data: CC BY 4.0, by Kothari et al. (2020).

## Contact

Hong-Gyu Park, Changwon National University, hgpark@changwon.ac.kr
