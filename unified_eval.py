# -*- coding: utf-8 -*-
"""unified_eval — one scoring rule, one detector list and one set of trained models for all three datasets.

  R   commercial reproducibility   CNC real recordings, reference = Tobii Pro Lab I-VT (Attention) labels
  As  synthetic accuracy           synthetic recordings on real CNC head motion, reference = generated truth
  Ae  external reference agreement Gaze-in-Wild, reference = human labels (see giw_validation.py)
  P   rotational kinematic inconsistency: share of detected-fixation samples whose head-rotation-compensated
      gaze speed W exceeds 20/30/50/75/100 deg/s (head translation is outside this measure)
  M   missingness robustness, N noise robustness, T runtime

Unified scoring rule (score_unified):
  * scored samples: reference is fixation or non-fixation (Pro Lab 'Unclassified', GIW unlabelled/blink and
    all missing samples are left out) and the detector produced a label (not 'eyes not found');
  * detector 'unclassified' counts as non-fixation;
  * main measure: binary Cohen's kappa (fixation vs non-fixation); also fixation F1, non-fixation F1, event F1;
  * kappa4 = the earlier 4-class kappa over all samples (pb.kappa), kept only to link to the earlier tables.

Model configurations reproduce 03_added_analysis_v3:
  RF          = pb.make_models()['A4 RandomForest'] on pb.features (eye only), 80 000 training samples
  CNN-BiLSTM  = added_analysis.train_seq(arch='cnn_blstm', hidden=32), features eye + Kalman speed + W ('kf'),
                lambda 0 / 0.3 / 1 ('Physics CNN'), post_fix(merge=False). W is an input, so these networks
                need the IMU at inference too.
"""
import itertools, json, time
from pathlib import Path
import numpy as np
import pandas as pd

import prolab_bench as pb
import eyehead_v52 as eh
import added_analysis as aa
from prolab_bench import F, S, U, N

SEED = 20261215
P_THR = (20, 30, 50, 75, 100)
CURVE_THR = (20, 30, 40, 50, 60, 75, 100, 125, 150)

MAIN_RULES = ["I-VT 100 (Tobii reproduction)", "I-VT 50", "I-VT 30", "I2MC", "Adaptive KF",
              "IMU-comp I-VT 50", "IMU-comp I-VT 30", "EKF 50", "EKF 30"]
APPX_RULES = ["I-DT", "I-HMM", "I-KF", "Kalman+RTS I-VT 100", "IMU-comp I-VT 100", "EKF 100"]
NN_CFG = {"CNN-BiLSTM": 0.0, "Physics CNN lambda=0.3": 0.3, "Physics CNN lambda=1": 1.0}
MAIN_LEARNED = ["RF"] + list(NN_CFG)
APPX_LEARNED = ["RF + IMU"]
MAIN = MAIN_RULES + MAIN_LEARNED
# P of IMU-comp I-VT at or above its own threshold is ~0 by construction (it thresholds the same W)
BY_CONSTRUCTION = {"IMU-comp I-VT 30": 30, "IMU-comp I-VT 50": 50, "IMU-comp I-VT 100": 100}
DESCRIPTION = {
    "I-VT 100 (Tobii reproduction)": "eye-in-head speed (median-3, 20 ms) > 100 deg/s; Tobii merge/discard",
    "I-VT 50": "same, threshold 50 (eye-in-head)", "I-VT 30": "same, threshold 30 (eye-in-head)",
    "I2MC": "two-means clustering in 200 ms windows (official package, Hessels 2017)",
    "Adaptive KF": "Kalman speed with on-line measurement-noise adaptation, then I-VT 100",
    "IMU-comp I-VT 50": "world-referenced speed W=|e+(Rw)xg| > 50", "IMU-comp I-VT 30": "same, 30",
    "EKF 50": "eye-head fusion EKF + RTS, world gaze rate > 50 (proposed)", "EKF 30": "same, 30",
    "I-DT": "dispersion <= 1 deg in 100 ms windows", "I-HMM": "2-state HMM on log speed",
    "I-KF": "Kalman-predicted vs observed velocity, chi-square", "Kalman+RTS I-VT 100": "Kalman/RTS speed, I-VT 100",
    "IMU-comp I-VT 100": "W > 100", "EKF 100": "EKF, 100",
    "RF": "random forest, eye features, trained on Pro Lab labels",
    "RF + IMU": "RF with W, head-induced speed and EKF speed added",
    "CNN-BiLSTM": "CNN + bidirectional LSTM, eye + Kalman speed + W inputs, Pro Lab labels",
    "Physics CNN lambda=0.3": "same + penalty for fixation while W > 60 deg/s (proposed)",
    "Physics CNN lambda=1": "same, lambda 1"}


# ====================================================================== scoring
def kappa_bin(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if len(a) == 0: return np.nan
    po = np.mean(a == b); p1, q1 = a.mean(), b.mean(); pe = p1 * q1 + (1 - p1) * (1 - q1)
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def _f1(p, g):
    tp = np.sum(p & g); pr = tp / max(p.sum(), 1); rc = tp / max(g.sum(), 1)
    return float(2 * pr * rc / max(pr + rc, 1e-9))


def score_unified(t, lab, gold):
    """gold in pb codes (F, S, U, N). See module docstring."""
    m = np.isin(gold, [F, S]) & (lab != N)
    pf, gf = lab[m] == F, gold[m] == F
    ef1, on = pb.event_f1(pb.events(t, lab, F), pb.events(t, np.where(np.isin(gold, [F, S]), gold, N), F))
    return dict(kappa=kappa_bin(pf, gf), fix_F1=_f1(pf, gf), nonfix_F1=_f1(~pf, ~gf), fix_event_F1=ef1,
                onset_mae_ms=on, acc=float(np.mean(pf == gf)) if m.any() else np.nan, n_scored=int(m.sum()),
                fix_share_ref=float(gf.mean()) if m.any() else np.nan, kappa4=float(pb.kappa(lab, gold)))


def p_metrics(lab, W, valid=None):
    """Rotational kinematic inconsistency of detected fixations, and fixation coverage."""
    valid = np.isfinite(W) if valid is None else valid
    fx = (lab == F) & np.isfinite(W)
    out = {f"P{th}": float(np.mean(W[fx] > th)) if fx.any() else np.nan for th in P_THR}
    out.update(fixW_median=float(np.median(W[fx])) if fx.any() else np.nan,
               fixW_p95=float(np.percentile(W[fx], 95)) if fx.any() else np.nan,
               fix_coverage=float(np.mean(lab[valid] == F)) if valid.any() else np.nan)
    return out


# ====================================================================== rule-based detectors
def speeds(t, g, ti, gy, R, lag, bias=None, ekf=True):
    """Eye-in-head speed, world speed W, head-induced speed Hs and EKF speed, with timings (s)."""
    out, tm = {}, {}
    t0 = time.perf_counter(); out["ve"] = pb.vel_median_adjacent(t, g); tm["ve"] = time.perf_counter() - t0
    if ti is not None:
        t0 = time.perf_counter(); out["W"], out["Hs"] = aa.world_speed(t, g, ti, gy, R, lag, bias); tm["W"] = time.perf_counter() - t0
        if ekf:
            t0 = time.perf_counter(); out["ekf"] = aa.ekf_world(t, g, ti, gy, R, lag, bias=bias); tm["ekf"] = time.perf_counter() - t0
    return out, tm


def rule_detectors(t, g, sp, tm, appendix=True, i2mc=True, only=None):
    """Labels and runtimes (s) for every rule-based detector that the speeds allow."""
    want = lambda n: only is None or n in only
    fns = {"I-VT 100 (Tobii reproduction)": ("ve", lambda: pb.ivt(t, g, sp["ve"])),
           "I-VT 50": ("ve", lambda: pb.ivt(t, g, sp["ve"], thr=50)),
           "I-VT 30": ("ve", lambda: pb.ivt(t, g, sp["ve"], thr=30)),
           "Adaptive KF": (None, lambda: aa.adaptive_kf_ivt(t, g))}
    if i2mc and aa.i2mc_available(): fns["I2MC"] = (None, lambda: aa.i2mc_official(t, g))
    if "W" in sp:
        for thr in (50, 30) + ((100,) if appendix else ()):
            fns[f"IMU-comp I-VT {thr}"] = ("W", lambda thr=thr: pb.ivt(t, g, sp["W"], thr=thr))
    if "ekf" in sp:
        for thr in (50, 30) + ((100,) if appendix else ()):
            fns[f"EKF {thr}"] = ("ekf", lambda thr=thr: pb.ivt(t, g, sp["ekf"], thr=thr))
    if appendix:
        fns.update({"I-DT": (None, lambda: aa.idt(t, g)), "I-HMM": (None, lambda: aa.ihmm(t, g)),
                    "I-KF": (None, lambda: aa.ikf(t, g)),
                    "Kalman+RTS I-VT 100": (None, lambda: pb.ivt(t, g, pb.kalman_rts(t, g)[0]))})
    labs, rt = {}, {}
    for name, (dep, fn) in fns.items():
        if not want(name): continue
        t0 = time.perf_counter()
        try:
            labs[name] = fn()
        except Exception as ex:
            print(f"  {name} failed: {ex}"); continue
        rt[name] = time.perf_counter() - t0 + (tm.get(dep, 0.0) if dep else 0.0) + (tm.get("ve", 0) if dep in ("W", "ekf") else 0)
    return labs, rt


def threshold_curves(t, g, sp, thrs=CURVE_THR):
    """Labels of the three velocity-threshold families at every threshold in thrs."""
    out = {}
    for key, fam in (("ve", "I-VT (eye-in-head)"), ("W", "IMU-comp I-VT"), ("ekf", "EKF")):
        if key in sp:
            for th in thrs: out[(fam, th)] = pb.ivt(t, g, sp[key], thr=th)
    return out


# ====================================================================== learned models
def rf_features(t, g, sp=None, imu=False):
    X = pb.features(t, g)
    if imu:
        X = np.column_stack([X] + [np.log1p(np.nan_to_num(sp[k], nan=0.0)) for k in ("W", "Hs", "ekf")])
    return X


def train_rf(Xs, ys, seed=SEED, n_train=80000):
    X, y = np.vstack(Xs), np.concatenate(ys); m = y != N
    pick = np.random.default_rng(seed).choice(m.sum(), min(n_train, m.sum()), replace=False)
    return pb.make_models(seed)["A4 RandomForest"].fit(X[m][pick], y[m][pick])


def rf_predict(mdl, t, g, X):
    return pb.post(t, g, mdl.predict(X))


def nn_features(t, g, W):
    return aa.seq_features(t, g, W, kf_speed=pb.kalman_rts(t, g)[0])


def train_nn(Xs, ys, Ws, lam, epochs=12, device=None, seed=SEED):
    return aa.train_seq(Xs, ys, Ws, arch="cnn_blstm", hidden=32, lam=lam, epochs=epochs, seed=seed, device=device)


def nn_predict(net, t, g, X):
    return aa.post_fix(t, g, aa.predict_seq(net, X), merge=False)


def build_net(nf, arch="cnn_blstm", hidden=32):
    """Same layers and names as the network inside added_analysis.train_seq, so saved weights load."""
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv1d(nf, hidden, 5, padding=2), nn.ReLU(), nn.Conv1d(hidden, hidden, 5, padding=2), nn.ReLU()) if arch == "cnn_blstm" else None
            rin = hidden if arch == "cnn_blstm" else nf
            self.rnn = (nn.GRU if arch == "bigru" else nn.LSTM)(rin, hidden, batch_first=True, bidirectional=True)
            self.out = nn.Linear(2 * hidden, 3)

        def forward(self, x):
            if self.conv is not None: x = self.conv(x.transpose(1, 2)).transpose(1, 2)
            return self.out(self.rnn(x)[0])
    return Net()


def save_models(model_dir, rf=None, rf_imu=None, nets=None, meta=None):
    import joblib
    d = Path(model_dir); d.mkdir(parents=True, exist_ok=True)
    if rf is not None: joblib.dump(rf, d / "rf.joblib")
    if rf_imu is not None: joblib.dump(rf_imu, d / "rf_imu.joblib")
    if nets:
        import torch
        for name, net in nets.items():
            torch.save(dict(state={k: v.cpu() for k, v in net.state_dict().items()}, nf=int(net.conv[0].in_channels),
                            arch="cnn_blstm", hidden=32, lam=NN_CFG[name]), d / f"nn_{_slug(name)}.pt")
    (d / "models_meta.json").write_text(json.dumps(meta or {}, indent=1, ensure_ascii=False), encoding="utf-8")


def load_models(model_dir, device=None):
    import joblib
    d = Path(model_dir); out = {}
    if (d / "rf.joblib").exists(): out["RF"] = joblib.load(d / "rf.joblib")
    if (d / "rf_imu.joblib").exists(): out["RF + IMU"] = joblib.load(d / "rf_imu.joblib")
    try:
        import torch
    except Exception:
        return out
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    for name in NN_CFG:
        p = d / f"nn_{_slug(name)}.pt"
        if p.exists():
            ck = torch.load(p, map_location="cpu")
            net = build_net(ck["nf"], ck["arch"], ck["hidden"]); net.load_state_dict(ck["state"]); net.to(dev).eval(); net.device_ = dev
            out[name] = net
    return out


def _slug(s):
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


def learned_labels(models, t, g, sp, tm=None, which=None):
    """Labels from loaded/trained models; features are computed once per kind. Returns labels, runtimes (s)."""
    labs, rt = {}, {}; tm = tm or {}
    want = lambda n: (which is None or n in which) and n in models
    if want("RF") or want("RF + IMU"):
        for name, imu in (("RF", False), ("RF + IMU", True)):
            if not want(name) or (imu and "W" not in sp): continue
            t0 = time.perf_counter(); X = rf_features(t, g, sp, imu); labs[name] = rf_predict(models[name], t, g, X)
            rt[name] = time.perf_counter() - t0 + (tm.get("W", 0) + tm.get("ekf", 0) if imu else 0)
    nn_names = [n for n in NN_CFG if want(n)]
    if nn_names and "W" in sp:
        t0 = time.perf_counter(); X = nn_features(t, g, sp["W"]); tf = time.perf_counter() - t0 + tm.get("W", 0)
        for n in nn_names:
            t0 = time.perf_counter(); labs[n] = nn_predict(models[n], t, g, X); rt[n] = time.perf_counter() - t0 + tf
    return labs, rt


# ====================================================================== synthetic data (03 generator + non-ideal VOR)
def synthesize_ext(t, ti, gy, R, lag, ok_mask, noise_deg, rng, fix_durs, max_ecc=30.0, vor_gain=1.0, vor_delay=0.0):
    """added_analysis.synthesize with two departures from perfect compensation:
       vor_gain < 1 : during fixations the eye counter-rotates only vor_gain of the head rotation, so world gaze
                      slips by (1 - vor_gain) of the head rotation;
       vor_delay > 0: the eye follows the head orientation of vor_delay seconds earlier.
       Truth stays 'fixation' in both cases. With vor_gain=1, vor_delay=0 the output equals aa.synthesize
       for the same rng state."""
    w = (gy - eh.gyro_bias(gy)) @ R.T
    wt = np.column_stack([np.interp(t, ti + lag, w[:, k]) for k in range(3)])
    n = len(t); gh = np.zeros((n, 3)); lab = np.full(n, F)
    Hh = np.eye(3); Hist = np.zeros((n, 3, 3)); gw = np.array([0., 0., 1.]); k = 0
    dl = np.searchsorted(t, t - vor_delay) if vor_delay > 0 else None
    rv = aa._rotvec_to_mat

    def step(k):
        nonlocal Hh, gw
        if k:
            inc = np.radians(wt[k]) * (t[k] - t[k - 1])
            if vor_gain != 1.0: gw = rv(Hh @ inc * (1 - vor_gain)) @ gw
            Hh = Hh @ rv(inc)
        Hist[k] = Hh
        return Hist[dl[k]] if dl is not None else Hh

    while k < n:
        dur = float(rng.choice(fix_durs)); end_t = t[k] + dur
        while k < n and t[k] < end_t:
            Hd = step(k); e = Hd.T @ gw; gh[k] = e; lab[k] = F
            if np.degrees(np.arccos(np.clip(e[2], -1, 1))) > max_ecc: k += 1; break
            k += 1
        if k >= n: break
        A = float(np.clip(rng.gamma(2.0, 4.0), 2, 20)); D = (2.2 * A + 21) / 1000
        cur = Hh @ np.array([0., 0., 1.])
        ax = np.cross(gw, cur); ax = ax / np.linalg.norm(ax) if np.linalg.norm(ax) > 1e-6 else np.cross(gw, [0, 1, 0])
        ax = ax / np.linalg.norm(ax)
        ang = np.radians(rng.uniform(-60, 60)); rot = rv(cur * ang)
        ax = rot @ ax; g0 = gw.copy(); g1 = rv(ax * np.radians(A)) @ g0
        t0 = t[k]
        while k < n and t[k] < t0 + D:
            gsave = gw; Hd = step(k); gw = gsave                  # no VOR slip during the saccade itself
            s = (t[k] - t0) / D; s = 0.5 - 0.5 * np.cos(np.pi * s)
            gcur = rv(ax * np.radians(A) * s) @ g0
            gh[k] = Hd.T @ gcur; lab[k] = S; k += 1
        gw = g1
    noise = rng.normal(0, np.radians(noise_deg), (n, 2))
    az = np.arctan2(gh[:, 0], gh[:, 2]) + noise[:, 0]; el = np.arcsin(np.clip(gh[:, 1], -1, 1)) + noise[:, 1]
    gn = np.column_stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    keep = np.asarray(ok_mask[:n]) if ok_mask is not None else np.ones(n, bool)
    gn[~keep] = np.nan; lab[~keep] = N
    return gn, lab


def noise_level(g):
    """Noise estimate used by 03 for the synthetic recordings (robust, deg per axis)."""
    ok = np.isfinite(g).all(1)
    return max(1.4826 * np.nanmedian(np.abs(np.diff(pb.to_angles(g)[ok], axis=0))) / np.sqrt(2), 0.05)


def noise_hf(t, g, gap=0.035):
    """High-frequency noise per axis (deg): robust SD of the second difference / sqrt(6). Smooth eye and head
    motion cancels in the second difference, so this is closer to measurement noise than noise_level()."""
    a = pb.to_angles(g); ok = np.isfinite(a).all(1); dt = np.diff(t)
    k = ok[:-2] & ok[1:-1] & ok[2:] & (dt[:-1] <= gap) & (dt[1:] <= gap)
    d2 = a[2:][k] - 2 * a[1:-1][k] + a[:-2][k]
    return float(np.median([1.4826 * np.median(np.abs(d2[:, j])) / np.sqrt(6) for j in range(2)])) if k.any() else np.nan


def rms_s2s(t, g, fix_mask, head_speed=None, head_max=5.0, gap=0.035):
    """RMS sample-to-sample angular distance (deg) inside fixations while the head is (nearly) still."""
    ok = np.isfinite(g).all(1); dt = np.diff(t)
    m = ok[:-1] & ok[1:] & fix_mask[:-1] & fix_mask[1:] & (dt <= gap)
    if head_speed is not None: m &= np.nan_to_num(head_speed[:-1], nan=1e9) < head_max
    d = pb.ang(g[:-1][m], g[1:][m]) if m.any() else np.array([np.nan])
    return float(np.sqrt(np.nanmean(np.asarray(d) ** 2))), int(m.sum())


def add_gaze_noise(g, sigma_deg, rng):
    if sigma_deg <= 0: return g
    a = np.radians(pb.to_angles(g)) + rng.normal(0, np.radians(sigma_deg), (len(g), 2))
    out = np.column_stack([np.sin(a[:, 0]) * np.cos(a[:, 1]), np.sin(a[:, 1]), np.cos(a[:, 0]) * np.cos(a[:, 1])])
    out[~np.isfinite(g).all(1)] = np.nan
    return out


def perturb_gyro(ti, gy, rng, noise=0.0, bias=0.0, misalign_deg=0.0):
    """Sensor errors seen by the detectors only: white noise (deg/s), constant bias (deg/s, random direction),
    axis misalignment (deg, random axis)."""
    g2 = gy.copy()
    if misalign_deg:
        ax = rng.normal(size=3); ax /= np.linalg.norm(ax); g2 = g2 @ aa._rotvec_to_mat(ax * np.radians(misalign_deg)).T
    if bias:
        b = rng.normal(size=3); g2 = g2 + b / np.linalg.norm(b) * bias
    if noise: g2 = g2 + rng.normal(0, noise, g2.shape)
    return g2


# ====================================================================== missingness
def make_mask(kind, n, valid, target_valid, gap_lens, rng, ok_ref=None):
    """Keep-mask. 'mcar': random samples; 'block': runs drawn from gap_lens; 'transplant': the real CNC pattern."""
    if kind == "transplant":
        return eh.make_mask("transplant", n, valid, ok_ref, rng)
    keep = np.ones(n, bool); n_drop = int(valid.sum() - target_valid * n)
    if n_drop <= 0: return keep
    if kind == "mcar":
        keep[rng.choice(np.flatnonzero(valid), n_drop, replace=False)] = False; return keep
    dropped = 0
    while dropped < n_drop:
        L = int(rng.choice(gap_lens)); s = int(rng.integers(0, max(n - L, 1)))
        newly = valid[s:s + L] & keep[s:s + L]; keep[s:s + L] = False; dropped += int(newly.sum())
    return keep


def missing_metrics(t, lab_masked, lab_full, gold, keep):
    """Beyond kappa on what remains: coverage of reference fixations (masked samples count as missed),
    recovery of masked reference-fixation samples, event fragmentation and mean duration shift."""
    gf = gold == F
    ev_m, ev_f = pb.events(t, lab_masked, F), pb.events(t, lab_full, F)
    dur = lambda ev: float(np.mean(np.diff(ev, axis=1)) * 1000) if len(ev) else np.nan
    return dict(fix_coverage_ref=float(np.mean(lab_masked[gf] == F)) if gf.any() else np.nan,
                masked_fix_recovered=float(np.mean(lab_masked[gf & ~keep] == F)) if (gf & ~keep).any() else np.nan,
                fragmentation=len(ev_m) / max(len(ev_f), 1), d_mean_fix_ms=dur(ev_m) - dur(ev_f))


# ====================================================================== statistics
def per_unit(df, metric, unit, by):
    """Average within unit (e.g. recording, or trial then participant)."""
    return df.groupby(list(by) + list(unit), as_index=False)[metric].mean()


def boot_ci(x, n=2000, seed=SEED):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2: return np.nan, np.nan
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summarize(df, metric, unit_cols, by=("algo",)):
    """Mean over units (rows within a unit, e.g. draws, are averaged first) with bootstrap 95% CI."""
    u = df.groupby(list(by) + list(unit_cols), as_index=False)[metric].mean()
    rows = []
    for k, x in u.groupby(list(by)):
        lo, hi = boot_ci(x[metric]); k = k if isinstance(k, tuple) else (k,)
        rows.append(dict(zip(by, k), mean=x[metric].mean(), ci_lo=lo, ci_hi=hi, sd=x[metric].std(), n_units=len(x)))
    return pd.DataFrame(rows)


def paired_tests(unit_df, pairs, metric="kappa", unit="P", algo_col="algo"):
    """Paired Wilcoxon signed-rank per unit, Holm-corrected; mean difference with bootstrap CI and
    matched-pairs rank-biserial correlation."""
    from scipy.stats import wilcoxon
    w = unit_df.pivot_table(index=unit, columns=algo_col, values=metric)
    rows = []
    for a, b in pairs:
        if a not in w or b not in w: continue
        d = (w[a] - w[b]).dropna()
        if len(d) < 2: continue
        try:
            p = wilcoxon(d, zero_method="wilcox").pvalue if (d != 0).any() else 1.0
        except ValueError:
            p = np.nan
        r = np.sign(d) * pd.Series(np.abs(d)).rank().values; rb = float(r.sum() / np.abs(r).sum()) if np.abs(r).sum() else 0.0
        lo, hi = boot_ci(d)
        rows.append(dict(a=a, b=b, mean_diff=float(d.mean()), ci_lo=lo, ci_hi=hi, n=len(d), a_better=int((d > 0).sum()),
                         p_wilcoxon=p, rank_biserial=rb))
    out = pd.DataFrame(rows)
    if len(out):
        order = np.argsort(out.p_wilcoxon.fillna(1).values); m = len(out); adj = np.zeros(m); run = 0
        for r_, i in enumerate(order):
            run = max(run, min(1.0, (m - r_) * (out.p_wilcoxon.fillna(1).iloc[i]))); adj[i] = run
        out["p_holm"] = adj
    return out


def friedman(unit_df, algos, metric="kappa", unit="P", algo_col="algo"):
    from scipy.stats import friedmanchisquare
    w = unit_df.pivot_table(index=unit, columns=algo_col, values=metric)[algos].dropna()
    if len(w) < 3: return dict(n=len(w), chi2=np.nan, p=np.nan)
    st = friedmanchisquare(*[w[a] for a in algos]); return dict(n=len(w), k=len(algos), chi2=float(st.statistic), p=float(st.pvalue))


def pareto(df, x, y, x_higher=True, y_higher=True):
    """Boolean Series: rows not dominated on (x, y)."""
    X = df[x].values * (1 if x_higher else -1); Y = df[y].values * (1 if y_higher else -1); keep = []
    for i in range(len(df)):
        dom = np.any((X >= X[i]) & (Y >= Y[i]) & ((X > X[i]) | (Y > Y[i])))
        keep.append(not dom and np.isfinite(X[i]) and np.isfinite(Y[i]))
    return pd.Series(keep, index=df.index)
