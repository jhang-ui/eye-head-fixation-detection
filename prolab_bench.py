# -*- coding: utf-8 -*-
"""prolab_bench: benchmark of fixation/saccade classifiers against the Tobii Pro Lab I-VT (Attention) export.

Gold labels: per-sample 'Eye movement type' from the Pro Lab export (Fixation / Saccade / Unclassified /
EyesNotFound), aligned 1:1 with raw gazedata samples (identical timestamps, checked below).
Algorithms see only the raw Tobii Pro Glasses 3 gaze direction (and gyroscope where stated).
"""
import gzip, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

F, S, U, N = 0, 1, 2, 3            # fixation, saccade, unclassified, eyes not found
LAB = {"Fixation": F, "Saccade": S, "Unclassified": U, "EyesNotFound": N}
FLIP = np.diag([1., -1., -1.])     # gyro -> gaze frame, estimated earlier from the vestibulo-ocular relation


def ang(a, b):
    c = np.clip(np.sum(a * b, -1), -1, 1); return np.degrees(np.arccos(c))


# ---------------------------------------------------------------- velocity estimators
def vel_adjacent(t, g, gap=0.035):
    """v5.1 style: angle between sample i and i+1 / dt, assigned to sample i (and i+1 takes the backward value)."""
    n = len(t); v = np.full(n, np.nan)
    ok = np.isfinite(g).all(1); dt = np.diff(t)
    adj = ok[:-1] & ok[1:] & (dt > 0) & (dt <= gap)
    fw = np.full(n - 1, np.nan); fw[adj] = ang(g[:-1][adj], g[1:][adj]) / dt[adj]
    v[:-1] = fw; v[1:] = np.where(np.isnan(v[1:]), fw, v[1:])
    return v


def median3(t, g, gap=0.035):
    h = g.copy(); ok = np.isfinite(g).all(1); dt = np.diff(t)
    i = np.arange(1, len(t) - 1)
    k = ok[i - 1] & ok[i] & ok[i + 1] & (dt[i - 1] <= gap) & (dt[i] <= gap)
    i = i[k]
    h[i] = np.median(np.stack([g[i - 1], g[i], g[i + 1]]), 0)
    return h / np.linalg.norm(h, axis=1, keepdims=True)


def vel_central(t, g, gap=0.035):
    """Tobii-like: median-3 noise reduction, then angle over the window (i-1, i+1)."""
    h = median3(t, g, gap); n = len(t); v = np.full(n, np.nan); ok = np.isfinite(h).all(1)
    i = np.arange(1, n - 1); dt = t[i + 1] - t[i - 1]
    k = ok[i - 1] & ok[i + 1] & (dt > 0) & (dt <= 2 * gap)
    v[i[k]] = ang(h[i - 1][k], h[i + 1][k]) / dt[k]
    # ends of valid runs: fall back to the one-sided difference
    w = vel_adjacent(t, h, gap); fill = np.isnan(v) & ok
    v[fill] = w[fill]
    return v


def vel_median_adjacent(t, g, gap=0.035):
    """Tobii defaults at 50 Hz: median-3 noise reduction, then a 20 ms (one-interval) velocity window."""
    return vel_adjacent(t, median3(t, g, gap), gap)


def to_angles(g):
    az = np.degrees(np.arctan2(g[:, 0], g[:, 2])); el = np.degrees(np.arctan2(g[:, 1], np.hypot(g[:, 0], g[:, 2])))
    return np.column_stack([az, el])


def kalman_rts(t, g, sigma_meas=None, sigma_acc=2000.0, max_gap=0.075):
    """Constant-velocity Kalman filter + Rauch-Tung-Striebel smoother on azimuth/elevation (deg).
    Missing samples are bridged by prediction for gaps up to max_gap; longer gaps restart the filter.
    Returns smoothed angular speed (deg/s) per sample (NaN where the sample is invalid)."""
    x_obs = to_angles(g); ok = np.isfinite(x_obs).all(1); n = len(t)
    if sigma_meas is None:  # robust sample-to-sample noise from the data itself
        d = np.diff(x_obs[ok], axis=0); sigma_meas = float(1.4826 * np.median(np.abs(d - np.median(d, 0))) / np.sqrt(2))
        sigma_meas = max(sigma_meas, 0.05)
    R = sigma_meas ** 2; speed = np.full(n, np.nan)
    # segment by long gaps
    vi = np.flatnonzero(ok)
    if len(vi) < 3: return speed, sigma_meas
    breaks = np.flatnonzero(np.diff(t[vi]) > max_gap) + 1
    for seg in np.split(vi, breaks):
        if len(seg) < 3: continue
        idx = np.arange(seg[0], seg[-1] + 1)                # include missing samples inside (predict-only)
        m = len(idx); xs = np.zeros((m, 2, 2)); Ps = np.zeros((m, 2, 2, 2)); xp = np.zeros_like(xs); Pp = np.zeros_like(Ps); Fs = np.zeros((m, 2, 2))
        for ax in range(2):
            x = np.array([x_obs[idx[0], ax], 0.0]); P = np.diag([R, 1e4])
            for j in range(m):
                dt = t[idx[j]] - t[idx[j - 1]] if j else 0.02
                Fm = np.array([[1, dt], [0, 1]]); Q = sigma_acc ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
                if j: x = Fm @ x; P = Fm @ P @ Fm.T + Q
                xp[j, ax], Pp[j, ax], Fs[j] = x, P, Fm
                if ok[idx[j]]:
                    y = x_obs[idx[j], ax] - x[0]; Sg = P[0, 0] + R; K = P[:, 0] / Sg
                    x = x + K * y; P = P - np.outer(K, P[0, :])
                xs[j, ax], Ps[j, ax] = x, P
            for j in range(m - 2, -1, -1):           # RTS smoother
                Fm = Fs[j + 1]; C = Ps[j, ax] @ Fm.T @ np.linalg.inv(Pp[j + 1, ax])
                xs[j, ax] = xs[j, ax] + C @ (xs[j + 1, ax] - xp[j + 1, ax])
                Ps[j, ax] = Ps[j, ax] + C @ (Ps[j + 1, ax] - Pp[j + 1, ax]) @ C.T
        el = np.radians(xs[:, 1, 0])
        sp = np.hypot(xs[:, 0, 1] * np.cos(el), xs[:, 1, 1])
        speed[idx] = sp
    speed[~ok] = np.nan
    return speed, sigma_meas


def adaptive_threshold(v, start=100.0, lam=6.0):
    """Nyström & Holmqvist-style iterative peak threshold (mean + lam*SD of samples below the threshold)."""
    pt = start; x = v[np.isfinite(v)]
    for _ in range(50):
        b = x[x < pt]; new = b.mean() + lam * b.std()
        if abs(new - pt) < 0.5: break
        pt = new
    return pt


# ---------------------------------------------------------------- I-VT post-processing (Tobii steps 5-7)
def runs(lab):
    e = np.r_[0, np.flatnonzero(np.diff(lab)) + 1, len(lab)]; return [(a, b, lab[a]) for a, b in zip(e[:-1], e[1:])]


def ivt(t, g, v, thr=100.0, merge=True, max_gap=0.075, max_ang=0.5, min_dur=0.060):
    ok = np.isfinite(g).all(1)
    lab = np.where(~ok, N, np.where(~np.isfinite(v), U, np.where(v < thr, F, S)))
    if merge:  # merge adjacent fixations separated by a short, small non-fixation gap
        rr = runs(lab); fix = [(a, b) for a, b, c in rr if c == F]
        for (a1, b1), (a2, b2) in zip(fix[:-1], fix[1:]):
            if t[a2] - t[b1 - 1] <= max_gap:
                m1 = g[a1:b1][ok[a1:b1]].mean(0); m2 = g[a2:b2][ok[a2:b2]].mean(0)
                if ang(m1 / np.linalg.norm(m1), m2 / np.linalg.norm(m2)) <= max_ang:
                    lab[b1:a2] = F
    for a, b, c in runs(lab):                   # discard short fixations
        if c == F:
            dur = t[b - 1] - t[a] + 0.02
            if dur < min_dur: lab[a:b] = U
    return lab


def gap_fill(t, g, max_gap=0.075):
    """Tobii gap fill-in: linear interpolation of the direction across invalid runs no longer than max_gap."""
    h = g.copy(); ok = np.isfinite(g).all(1)
    for a, b, c in runs(ok.astype(int)):
        if c == 0 and a > 0 and b < len(t) and t[b] - t[a - 1] <= max_gap:
            w = (t[a:b] - t[a - 1]) / (t[b] - t[a - 1])
            seg = (1 - w)[:, None] * g[a - 1] + w[:, None] * g[b]
            h[a:b] = seg / np.linalg.norm(seg, axis=1, keepdims=True)
    return h


# ---------------------------------------------------------------- metrics
def events(t, lab, cls=F):
    return np.array([(t[a], t[b - 1] + 0.02) for a, b, c in runs(lab) if c == cls]).reshape(-1, 2)


def event_f1(pred, ref, thr=0.5):
    if len(pred) == 0 or len(ref) == 0: return np.nan, np.nan
    pairs = []
    j0 = 0
    for i, (a, b) in enumerate(pred):
        while j0 < len(ref) and ref[j0, 1] <= a: j0 += 1
        j = j0
        while j < len(ref) and ref[j, 0] < b:
            iou = (min(b, ref[j, 1]) - max(a, ref[j, 0])) / (max(b, ref[j, 1]) - min(a, ref[j, 0]))
            if iou >= thr: pairs.append((iou, i, j))
            j += 1
    L, Rr, on = set(), set(), []
    for iou, i, j in sorted(pairs, reverse=True):
        if i in L or j in Rr: continue
        L.add(i); Rr.add(j); on.append(abs(pred[i, 0] - ref[j, 0]) * 1000)
    return 2 * len(L) / (len(pred) + len(ref)), (np.mean(on) if on else np.nan)


def kappa(a, b, k=4):
    M = np.zeros((k, k)); np.add.at(M, (a, b), 1); n = M.sum()
    po = np.trace(M) / n; pe = (M.sum(0) * M.sum(1)).sum() / n ** 2
    return (po - pe) / (1 - pe)


def score(t, lab, gold):
    pe, ge = events(t, lab), events(t, gold)
    f1, on = event_f1(pe, ge)
    return dict(kappa=kappa(lab, gold), sample_acc=float(np.mean(lab == gold)), fix_F1=f1, onset_mae_ms=on,
                n_fix=len(pe), n_fix_gold=len(ge),
                mean_fix_ms=float(np.mean(np.diff(pe, axis=1)) * 1000) if len(pe) else np.nan,
                mean_fix_ms_gold=float(np.mean(np.diff(ge, axis=1)) * 1000))


# ---------------------------------------------------------------- data access (paths come from the notebook)
# Recording map: anonymous ID -> (Pro Lab export key, raw folder relative to RAW_ROOT), plus the recording whose
# real data-loss pattern is replayed in the missing-data tests (54.8 % valid samples). The real map contains
# participant identifiers, so it is read from a local JSON file that is not part of the repository
# (environment variable EYE_RECORDING_MAP, default: recordings_local.json next to this file).
# See recordings_template.json for the format.
def _recording_map():
    p = Path(os.environ.get("EYE_RECORDING_MAP", Path(__file__).with_name("recordings_local.json")))
    if not p.exists():
        return {}, None
    m = json.loads(p.read_text(encoding="utf-8"))
    return {k: tuple(v) for k, v in m.get("recordings", {}).items()}, m.get("lowq_folder")


REC, LOWQ_FOLDER = _recording_map()


def read_raw(folder):
    """Parse Tobii Pro Glasses 3 gazedata.gz / imudata.gz: time, binocular-mean gaze direction, gyroscope."""
    folder = Path(folder); t, d = [], []
    with gzip.open(folder / "gazedata.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); x = r.get("data") or {}
            v = [np.array(e.get("gazedirection"), float) for e in (x.get("eyeleft") or {}, x.get("eyeright") or {})
                 if e.get("gazedirection") is not None and len(e.get("gazedirection")) == 3]
            t.append(r["timestamp"]); d.append(np.mean([a / np.linalg.norm(a) for a in v], 0) if v else [np.nan] * 3)
    ti, gy = [], []
    p = folder / "imudata.gz"
    if p.exists():
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line); x = r.get("data") or {}
                if "gyroscope" in x: ti.append(r["timestamp"]); gy.append(x["gyroscope"])
    g = np.array(d, float); g /= np.linalg.norm(g, axis=1, keepdims=True)
    return np.array(t), g, np.array(ti), np.array(gy, float).reshape(-1, 3)


def build_cache(raw_root, cache_dir, recs=REC, overwrite=False):
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    for lab, (_, folder) in recs.items():
        out = cache_dir / f"raw_{lab}.npz"
        if out.exists() and not overwrite: continue
        t0 = time.time(); t, g, ti, gy = read_raw(Path(raw_root) / folder)
        np.savez(out, t=t, g=g, ti=ti, gy=gy); print(f"{lab}: {len(t)} gaze, {len(ti)} gyro samples, {time.time()-t0:.0f}s")


def load(lab, cache_dir, export_dir):
    z = np.load(Path(cache_dir) / f"raw_{lab}.npz")
    t, g, ti, gy = z["t"], z["g"], z["ti"], z["gy"]
    e = pd.read_pickle(Path(export_dir) / f"export_{REC[lab][0]}.pkl")
    e = e[e.Sensor == "Eye Tracker"]
    ts = e["Recording timestamp"].to_numpy() / 1e6
    k = np.clip(np.searchsorted(t, ts - 1e-6), 0, len(t) - 1)      # export may be trimmed at the end
    assert np.allclose(t[k], ts, atol=2e-6) and len(np.unique(k)) == len(k), f"{lab}: raw and export do not align"
    t, g = t[k], g[k]
    gold = e["Eye movement type"].map(LAB).fillna(U).astype(int).to_numpy()
    imu_ok = len(ti) > 100 and np.all(np.diff(ti) > 0)
    return t, g, (ti, gy) if imu_ok else None, gold


# ---------------------------------------------------------------- learned detectors
def _shift(x, k):
    y = np.full_like(x, np.nan)
    if k > 0: y[k:] = x[:-k]
    elif k < 0: y[:k] = x[-k:]
    else: y[:] = x
    return y


def features(t, g, imu=None):
    ok = np.isfinite(g).all(1)
    vm = vel_median_adjacent(t, g)
    cols = {"v1": vel_adjacent(t, g), "vm": vm, "vc": vel_central(t, g)}
    for k in (-3, -2, -1, 1, 2, 3): cols[f"vm_{k}"] = _shift(vm, k)
    cols["acc"] = np.gradient(np.nan_to_num(vm), t)
    h = to_angles(g)
    for w in (2, 4):
        s = [pd.Series(h[:, ax]).rolling(2 * w + 1, center=True, min_periods=w + 1).std().to_numpy() for ax in range(2)]
        cols[f"disp{w}"] = np.hypot(*s)
    cols["valid_nb"] = pd.Series(ok.astype(float)).rolling(5, center=True, min_periods=1).mean().to_numpy()
    cols["dt_prev"] = np.r_[0.02, np.diff(t)]
    if imu is not None:
        ti, gy = imu
        w = np.column_stack([np.interp(t, ti, gy[:, k]) for k in range(3)]) @ FLIP.T
        hv = np.degrees(np.cross(np.radians(w), np.nan_to_num(g)))
        cols["head_speed"] = np.linalg.norm(w, axis=1); cols["head_proj"] = np.linalg.norm(hv, axis=1)
        e = np.full((len(t), 3), np.nan); dt = np.diff(t); adj = ok[:-1] & ok[1:] & (dt <= 0.035)
        e[:-1][adj] = np.degrees((g[1:][adj] - g[:-1][adj]) / dt[adj][:, None])
        cols["world_speed"] = np.linalg.norm(e + hv, axis=1)
    return pd.DataFrame(cols).fillna(-1.0).to_numpy()


def post(t, g, pred):
    lab = pred.copy(); lab[~np.isfinite(g).all(1)] = N
    for a, b, c in runs(lab):
        if c == F and (t[b - 1] - t[a] + 0.02) < 0.060: lab[a:b] = U
    return lab


def make_models(seed, n_jobs=-1, quick=False):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    return {"A4 RandomForest": RandomForestClassifier(n_estimators=20 if quick else 150, min_samples_leaf=5, n_jobs=n_jobs, random_state=seed),
            "A5 MLP(64-32)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=10 if quick else 60,
                                                                          early_stopping=True, random_state=seed))}


# ---------------------------------------------------------------- experiments
def rule_based(data):
    rows = []
    for lab, (t, g, imu, gold) in data.items():
        algos = {"A0 v5.1 style (adjacent diff, no merge)": ivt(t, g, vel_adjacent(t, g), merge=False),
                 "A1 Tobii I-VT defaults (median3, 20 ms, merge, 60 ms)": ivt(t, g, vel_median_adjacent(t, g)),
                 "A1b A1 with 40 ms window": ivt(t, g, vel_central(t, g)),
                 "A1' A1 + 75 ms gap fill": ivt(t, gap_fill(t, g), vel_median_adjacent(t, gap_fill(t, g))),
                 "A2 Kalman + RTS speed": ivt(t, g, kalman_rts(t, g)[0]),
                 "A3 adaptive threshold": ivt(t, g, vel_central(t, g), thr=adaptive_threshold(vel_central(t, g)))}
        for name, labv in algos.items():
            rows.append(dict(rec=lab, algo=name, **score(t, labv, gold)))
        print(lab, "rule-based done", flush=True)
    return pd.DataFrame(rows)


def learned(data, seed=20261215, n_train=80000, use_imu=False, n_jobs=-1, quick=False):
    recs = [r for r in data if (data[r][2] is not None or not use_imu)]
    X = {r: features(data[r][0], data[r][1], data[r][2] if use_imu else None) for r in recs}
    rows = []
    for test in recs:
        Xtr = np.vstack([X[r] for r in recs if r != test]); ytr = np.concatenate([data[r][3] for r in recs if r != test])
        m = ytr != N; Xtr, ytr = Xtr[m], ytr[m]
        pick = np.random.default_rng(seed).choice(len(ytr), min(n_train, len(ytr)), replace=False)
        t, g, imu, gold = data[test]
        for name, mdl in make_models(seed, n_jobs, quick).items():
            mdl.fit(Xtr[pick], ytr[pick])
            rows.append(dict(rec=test, algo=name + (" + IMU" if use_imu else ""), **score(t, post(t, g, mdl.predict(X[test])), gold)))
        print(test, "learned done", flush=True)
    return pd.DataFrame(rows)


def lowq_mask(raw_root):
    if LOWQ_FOLDER is None:
        raise FileNotFoundError("lowq_folder is not set in the local recording map (see README)")
    ok = []
    with gzip.open(Path(raw_root) / LOWQ_FOLDER / "gazedata.gz", "rt", encoding="utf-8") as f:
        for line in f: ok.append((json.loads(line).get("data") or {}).get("gaze2d") is not None)
    return np.array(ok)


def fix_stats(t, lab):
    ev = events(t, lab); return len(ev), float(np.mean(np.diff(ev, axis=1)) * 1000) if len(ev) else np.nan


def missing_test(data, ok_ref, draws=5, seed=20261215, n_train=80000, n_jobs=-1, quick=False):
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(seed); rows = []
    X = {r: features(data[r][0], data[r][1]) for r in data}
    for test, (t, g, imu, gold) in data.items():
        Xtr = np.vstack([X[r] for r in data if r != test]); ytr = np.concatenate([data[r][3] for r in data if r != test])
        m = ytr != N; pick = rng.choice(m.sum(), min(n_train, m.sum()), replace=False)
        rf = RandomForestClassifier(n_estimators=20 if quick else 150, min_samples_leaf=5, n_jobs=n_jobs, random_state=seed).fit(Xtr[m][pick], ytr[m][pick])
        def pipes(G, Xg):
            return {"A0 v5.1 style": ivt(t, G, vel_adjacent(t, G), merge=False),
                    "A1 Tobii I-VT defaults": ivt(t, G, vel_median_adjacent(t, G)),
                    "A1' + 75 ms gap fill": ivt(t, gap_fill(t, G), vel_median_adjacent(t, gap_fill(t, G))),
                    "A2 Kalman + RTS": ivt(t, G, kalman_rts(t, G)[0]),
                    "A4 RandomForest": post(t, G, rf.predict(Xg))}
        base = {k: fix_stats(t, v) for k, v in pipes(g, X[test]).items()}
        for mode in ("real pattern", "random"):
            for d in range(draws):
                if mode == "real pattern":
                    keep = np.roll(ok_ref, rng.integers(len(ok_ref)))[np.arange(len(t)) % len(ok_ref)]
                else:
                    valid = np.isfinite(g).all(1); keep = np.ones(len(t), bool)
                    n_drop = int(valid.sum() - ok_ref.mean() * len(t))
                    keep[rng.choice(np.flatnonzero(valid), max(n_drop, 0), replace=False)] = False
                gm = g.copy(); gm[~keep] = np.nan
                for k, lab in pipes(gm, features(t, gm)).items():
                    n_, ms_ = fix_stats(t, lab)
                    rows.append(dict(rec=test, mode=mode, draw=d, algo=k, valid=float(np.isfinite(gm).all(1).mean()),
                                     d_mean_fix_ms=ms_ - base[k][1], d_n_fix=n_ - base[k][0]))
        print(test, "missing-data test done", flush=True)
    return pd.DataFrame(rows)


COLS = ["kappa", "sample_acc", "fix_F1", "onset_mae_ms", "n_fix", "n_fix_gold", "mean_fix_ms", "mean_fix_ms_gold"]


def summary(df):
    return df.groupby("algo", sort=False)[COLS].mean().round(3)
