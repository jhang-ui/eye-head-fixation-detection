# -*- coding: utf-8 -*-
"""added_analysis — algorithms from the literature review that were not yet compared, a synthetic ground truth,
label-free physical checks, an eye-head fusion Kalman filter and sequence neural networks.

Reuses the v5.2 cache (CNC_eye_head_v52/cache/<id>.npz), the v5.2 axis mapping (results/v52_mapping.csv) and the
earlier benchmark results (results/bench_*.csv), so nothing from 01/02 is recomputed.

Three kinds of score, kept apart on purpose:
  R  reproducibility : agreement with Tobii Pro Lab I-VT (Attention) labels, 8 real recordings
  A  accuracy        : agreement with the true labels of synthetic recordings built from real head motion,
                       real noise level and real data-loss masks
  P  plausibility    : label-free checks on real data (world-referenced gaze speed inside detected fixations,
                       saccade main sequence)
"""
import itertools, time
from pathlib import Path
import numpy as np
import pandas as pd

import prolab_bench as pb
import eyehead_v52 as eh
from prolab_bench import F, S, U, N, ivt, runs, events, score, vel_median_adjacent, vel_adjacent, to_angles

CORE = list(pb.REC)


# ====================================================================== data
def load_core(cache_dir, export_dir, ids=CORE):
    """v5.2 cache + Pro Lab labels, aligned sample by sample (export is sometimes trimmed at the end)."""
    out = {}
    for lab in ids:
        t, g, ti, gy = eh.load_cached(cache_dir, lab)
        e = pd.read_pickle(Path(export_dir) / f"export_{pb.REC[lab][0]}.pkl"); e = e[e.Sensor == "Eye Tracker"]
        ts = e["Recording timestamp"].to_numpy() / 1e6
        k = np.clip(np.searchsorted(t, ts - 1e-6), 0, len(t) - 1)
        assert np.allclose(t[k], ts, atol=2e-6), lab
        gold = e["Eye movement type"].map(pb.LAB).fillna(U).astype(int).to_numpy()
        out[lab] = dict(t=t[k], g=g[k], ti=ti, gy=gy, gold=gold, imu=eh.imu_ok(ti, gy))
    return out


def read_mapping(results_dir):
    """Axis mapping and lag from 02_eye_head_v52 (v52_mapping.csv); falls back to diag(1,-1,-1), 80 ms."""
    p = Path(results_dir) / "v52_mapping.csv"
    if p.exists():
        m = pd.read_csv(p); best = m.perm.mode().iloc[0]
        R = np.array(eval(m[m.perm == best].R.iloc[0]), float); lag = float(m[m.perm == best].lag_ms.median()) / 1000
        return R, lag, f"v52_mapping.csv ({int((m.perm == best).sum())}/{len(m)} recordings agree)"
    return np.diag([1., -1., -1.]), 0.08, "default diag(1,-1,-1), 80 ms"


def world_speed(t, g, ti, gy, R, lag, bias=None):
    """Per-sample world-referenced gaze speed |e + (R w) x g| (deg/s) and head-induced speed, NaN where unknown."""
    bias = eh.gyro_bias(gy) if bias is None else bias
    p = eh.pairs(t, g, ti, gy, R, lag, bias)
    W = np.full(len(t), np.nan); Hs = np.full(len(t), np.nan)
    W[p["i"]] = np.linalg.norm(p["e"] + p["h"], axis=1); Hs[p["i"]] = np.linalg.norm(p["h"], axis=1)
    return W, Hs


# ====================================================================== literature algorithms (rule / model based)
def post_fix(t, g, lab, merge=True, min_dur=0.060):
    """Tobii-style merge (75 ms, 0.5 deg) and discard (< 60 ms) applied to any labelling."""
    ok = np.isfinite(g).all(1); lab = lab.copy(); lab[~ok] = N
    if merge:
        fix = [(a, b) for a, b, c in runs(lab) if c == F]
        for (a1, b1), (a2, b2) in zip(fix[:-1], fix[1:]):
            if t[a2] - t[b1 - 1] <= 0.075:
                m1, m2 = g[a1:b1][ok[a1:b1]].mean(0), g[a2:b2][ok[a2:b2]].mean(0)
                if pb.ang(m1 / np.linalg.norm(m1), m2 / np.linalg.norm(m2)) <= 0.5: lab[b1:a2] = F
    for a, b, c in runs(lab):
        if c == F and t[b - 1] - t[a] + 0.02 < min_dur: lab[a:b] = U
    return lab


def idt(t, g, disp=1.0, min_dur=0.100):
    """I-DT (Salvucci & Goldberg 2000): growing window with dispersion (x range + y range) <= disp deg."""
    a = to_angles(g); ok = np.isfinite(a).all(1); n = len(t); lab = np.where(ok, S, N); i = 0
    while i < n:
        if not ok[i]: i += 1; continue
        j = i
        while j < n and ok[j] and t[j] - t[i] < min_dur: j += 1
        if j >= n or not ok[j]: i = j + 1; continue
        w = a[i:j + 1]
        if np.ptp(w[:, 0]) + np.ptp(w[:, 1]) <= disp:
            while j + 1 < n and ok[j + 1]:
                w = a[i:j + 2]
                if np.ptp(w[:, 0]) + np.ptp(w[:, 1]) > disp: break
                j += 1
            lab[i:j + 1] = F; i = j + 1
        else:
            i += 1
    return lab


def ihmm(t, g, iters=6, p_stay=0.95):
    """I-HMM (Salvucci 2000; Komogortsev 2010): 2-state HMM on log speed, Viterbi re-estimation."""
    v = vel_median_adjacent(t, g); ok = np.isfinite(v); x = np.log10(np.where(ok, v, 1) + 1)
    mu = np.array([np.percentile(x[ok], 40), np.percentile(x[ok], 97)]); sd = np.array([0.3, 0.3])
    A = np.log(np.array([[p_stay, 1 - p_stay], [1 - p_stay, p_stay]]))
    lab = np.full(len(t), N)
    for _ in range(iters):
        st = np.full(len(t), -1)
        for a, b, c in runs(ok.astype(int)):
            if c != 1 or b - a < 2: continue
            xs = x[a:b]; ll = -0.5 * ((xs[:, None] - mu) / sd) ** 2 - np.log(sd)
            dp = np.zeros((b - a, 2)); bp = np.zeros((b - a, 2), int); dp[0] = ll[0] + np.log(0.5)
            for k in range(1, b - a):
                cand = dp[k - 1][:, None] + A; bp[k] = cand.argmax(0); dp[k] = cand.max(0) + ll[k]
            s = np.zeros(b - a, int); s[-1] = dp[-1].argmax()
            for k in range(b - a - 2, -1, -1): s[k] = bp[k + 1, s[k + 1]]
            st[a:b] = s
        for k in (0, 1):
            if (st == k).sum() > 10: mu[k], sd[k] = x[st == k].mean(), max(x[st == k].std(), 0.05)
        tr = np.ones((2, 2))
        for k in range(len(st) - 1):
            if st[k] >= 0 and st[k + 1] >= 0: tr[st[k], st[k + 1]] += 1
        A = np.log(tr / tr.sum(1, keepdims=True))
    slow = int(np.argmin(mu))
    lab[st == slow] = F; lab[(st >= 0) & (st != slow)] = S; lab[np.isfinite(v) & (st < 0)] = U
    return post_fix(t, g, lab)


def _kf_forward(z, dt, sigma_meas, sigma_acc, adaptive=False, beta=0.02):
    """1-D constant-velocity Kalman filter; returns predicted velocity, filtered velocity, innovations."""
    n = len(z); x = np.array([z[0], 0.0]); P = np.diag([sigma_meas ** 2, 1e4]); R = sigma_meas ** 2
    vp, vf, inn, S_ = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(n):
        if k:
            d = dt[k]; Fm = np.array([[1, d], [0, 1]]); Q = sigma_acc ** 2 * np.array([[d ** 4 / 4, d ** 3 / 2], [d ** 3 / 2, d ** 2]])
            x = Fm @ x; P = Fm @ P @ Fm.T + Q
        vp[k] = x[1]; y = z[k] - x[0]; s = P[0, 0] + R; inn[k], S_[k] = y, s
        if adaptive and k:                                   # Sage-Husa style measurement-noise adaptation (Toivanen 2016)
            R = max((1 - beta) * R + beta * (y * y - P[0, 0]), 0.25 * sigma_meas ** 2)
            s = P[0, 0] + R
        K = P[:, 0] / s; x = x + K * y; P = P - np.outer(K, P[0, :]); vf[k] = x[1]
    return vp, vf, inn, S_


def _segments(t, g, max_gap=0.035):
    ok = np.isfinite(g).all(1); idx = np.flatnonzero(ok)
    if len(idx) == 0: return []
    br = np.flatnonzero(np.diff(t[idx]) > max_gap) + 1
    return [s for s in np.split(idx, br) if len(s) >= 3]


def ikf(t, g, sigma_acc=500.0, window=5, alpha=0.99):
    """I-KF (Sauter 1991; Komogortsev 2010): chi-square test between observed and Kalman-predicted velocity."""
    from scipy.stats import chi2
    a = to_angles(g); lab = np.where(np.isfinite(a).all(1), U, N); chi = np.full(len(t), np.nan)
    sm = max(1.4826 * np.nanmedian(np.abs(np.diff(a[np.isfinite(a).all(1)], axis=0))) / np.sqrt(2), 0.05)
    for seg in _segments(t, g):
        dt = np.r_[0.02, np.diff(t[seg])]; tot = np.zeros(len(seg))
        for ax in range(2):
            vp, _, _, _ = _kf_forward(a[seg, ax], dt, sm, sigma_acc)
            vo = np.r_[0, np.diff(a[seg, ax]) / dt[1:]]
            d = vo - vp; s = 1.4826 * np.median(np.abs(d)) + 1e-6
            tot += (d / s) ** 2
        chi[seg] = pd.Series(tot).rolling(window, center=True, min_periods=1).sum().to_numpy()
    thr = chi2.ppf(alpha, 2 * window)
    ok = np.isfinite(chi); lab[ok] = np.where(chi[ok] > thr, S, F)
    return post_fix(t, g, lab)


def adaptive_kf_ivt(t, g, sigma_acc=2000.0, thr=100.0):
    """Toivanen (2016)-style Kalman filter with on-line measurement-noise adaptation, then I-VT."""
    a = to_angles(g); sp = np.full(len(t), np.nan)
    sm = max(1.4826 * np.nanmedian(np.abs(np.diff(a[np.isfinite(a).all(1)], axis=0))) / np.sqrt(2), 0.05)
    for seg in _segments(t, g):
        dt = np.r_[0.02, np.diff(t[seg])]
        v = [_kf_forward(a[seg, ax], dt, sm, sigma_acc, adaptive=True)[1] for ax in range(2)]
        sp[seg] = np.hypot(v[0] * np.cos(np.radians(a[seg, 1])), v[1])
    return ivt(t, g, sp, thr=thr)


def i2mc(t, g, win=0.2, interp_gap=0.1, cutoff_sd=2.0, min_fix=0.04, merge_gap=0.03, merge_ang=0.7):
    """Simplified I2MC (Hessels et al. 2017): 2-means clustering in moving 200 ms windows; samples where the
    cluster label switches get weight; fixations are runs of low averaged weight; nearby fixations merged.
    Left out: down-sampling stage, per-eye clustering, cubic interpolation, onset/offset refinement.
    The official implementation is i2mc_official() below."""
    h = pb.gap_fill(t, g, interp_gap); a = to_angles(h); ok = np.isfinite(a).all(1)
    wsum, wcnt = np.zeros(len(t)), np.zeros(len(t)); m = max(int(round(win / 0.02)), 4)
    for seg in _segments(t, h, max_gap=0.035):
        if len(seg) < m: continue
        X = a[seg]
        for s in range(0, len(seg) - m + 1):
            w = X[s:s + m]; c = w - w.mean(0)
            u = np.linalg.svd(c, full_matrices=False)[2][0]; p = c @ u
            o = np.sort(p); best, cut = np.inf, 0
            for k in range(1, m):
                sse = ((o[:k] - o[:k].mean()) ** 2).sum() + ((o[k:] - o[k:].mean()) ** 2).sum()
                if sse < best: best, cut = sse, o[k - 1]
            lab2 = (p > cut).astype(int); sw = np.r_[0, np.abs(np.diff(lab2))].astype(float)
            sw /= max(sw.sum(), 1)
            wsum[seg[s:s + m]] += sw; wcnt[seg[s:s + m]] += 1
    wt = np.where(wcnt > 0, wsum / np.maximum(wcnt, 1), np.nan)
    thr = np.nanmean(wt) + cutoff_sd * np.nanstd(wt)
    lab = np.where(~ok, N, np.where(np.isnan(wt), U, np.where(wt < thr, F, S)))
    lab[~np.isfinite(g).all(1)] = N                              # interpolated samples are not scored as data
    ok_g = np.isfinite(g).all(1)
    fix = [(a1, b1) for a1, b1, c in runs(lab) if c == F]
    for (a1, b1), (a2, b2) in zip(fix[:-1], fix[1:]):             # merge as I2MC does (30 ms, 0.7 deg by default)
        if t[a2] - t[b1 - 1] <= merge_gap + 0.02 and ok_g[a1:b1].any() and ok_g[a2:b2].any():
            m1, m2 = g[a1:b1][ok_g[a1:b1]].mean(0), g[a2:b2][ok_g[a2:b2]].mean(0)
            if pb.ang(m1 / np.linalg.norm(m1), m2 / np.linalg.norm(m2)) <= merge_ang: lab[b1:a2] = np.where(ok_g[b1:a2], F, N)
    for a1, b1, c in runs(lab):
        if c == F and t[b1 - 1] - t[a1] + 0.02 < min_fix: lab[a1:b1] = S
    return lab


def i2mc_available():
    try:
        import I2MC  # noqa
        return True
    except Exception:
        return False


def i2mc_official(t, g, downsamples=(2, 5), merge_deg=0.7, dist_cm=60.0, half_fov_deg=60.0, xres=4000):
    """Official I2MC (pip install I2MC; Hessels et al. 2017, Python port by Niehorster). The package expects
    screen pixels, so head-referenced gaze angles are projected onto a virtual flat screen (dist_cm away,
    +-half_fov_deg wide). Defaults changed for 50 Hz: the package default downsamples [2, 5, 10] leaves one
    sample per 200 ms window at x10 and crashes; the Chebyshev filter is off for the same reason. The merge
    distance is set in degrees (0.7) and converted to virtual pixels; other options are the package defaults."""
    import warnings, I2MC
    a = to_angles(g); ok = np.isfinite(a).all(1)
    width = 2 * dist_cm * np.tan(np.radians(half_fov_deg)); pix = width / xres
    x = dist_cm * np.tan(np.radians(a[:, 0])) / pix + xres / 2
    y = dist_cm * np.tan(np.radians(a[:, 1])) / pix + xres / 2
    x[~ok] = -xres; y[~ok] = -xres
    df = pd.DataFrame(dict(time=(t - t[0]) * 1000.0, average_X=x, average_Y=y))
    fs = 1.0 / np.median(np.diff(t))
    opt = dict(xres=xres, yres=xres, freq=float(round(fs)), missingx=-xres, missingy=-xres, scrSz=[width, width],
               disttoscreen=dist_cm, downsamples=list(downsamples), downsampFilter=False,
               maxMergeDist=float(dist_cm * np.tan(np.radians(merge_deg)) / pix))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = I2MC.I2MC(df, opt, logging=False)
    fix = res[0] if isinstance(res, tuple) else res
    lab = np.where(ok, S, N)
    if fix:
        for s0, e0 in zip(fix["start"], fix["end"]): lab[int(s0):int(e0) + 1] = F
    lab[~ok] = N
    return lab


def compensated_ivt(t, g, W, thr):
    """Larsson et al. (2016)-style: head motion removed with the IMU first, then I-VT on world-referenced speed."""
    return ivt(t, g, W, thr=thr)


def head_adaptive_ivt(t, g, Hs, a_thr, b):
    """Drews & Dierkes (2024)-style, IMU version: velocity threshold rises with head-motion intensity."""
    v = vel_median_adjacent(t, g); thr = a_thr + b * np.nan_to_num(Hs)
    ok = np.isfinite(g).all(1); lab = np.where(~ok, N, np.where(~np.isfinite(v), U, np.where(v < thr, F, S)))
    return post_fix(t, g, lab)


def tune_head_adaptive(data, train_ids, Hmap, grid_a=(60, 80, 100, 120, 150), grid_b=(0, 0.25, 0.5, 1.0)):
    """Coherent parameter tuning on training recordings only (mean fixation F1 against Pro Lab)."""
    best, arg = -1, None
    for a_thr, b in itertools.product(grid_a, grid_b):
        f = np.nanmean([score(data[i]["t"], head_adaptive_ivt(data[i]["t"], data[i]["g"], Hmap[i], a_thr, b), data[i]["gold"])["fix_F1"] for i in train_ids])
        if f > best: best, arg = f, (a_thr, b)
    return arg


# ====================================================================== eye-head fusion Kalman filter (EKF)
def _dir_from_angles(az, el):
    az, el = np.radians(az), np.radians(el)
    return np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])


def ekf_world(t, g, ti, gy, R, lag, sigma_u=3000.0, bias=None, max_gap=0.075):
    """Eye-head fusion filter. State x = [az, el, u_az, u_el]: eye-in-head angles and the WORLD-referenced
    gaze rate u. Gyro enters as a control input: d(angles)/dt = u - J(angles) * h_vec, with
    h_vec = (R w) x g, the head-induced change of a world-fixed direction (J converts a tangent vector to
    az/el rates; linearised at the current estimate, hence 'extended'). u follows a random walk with large
    process noise so saccades pass. Forward filter + RTS smoother. Returns |u| (deg/s) per sample."""
    bias = eh.gyro_bias(gy) if bias is None else bias
    a = to_angles(g); out = np.full(len(t), np.nan)
    sm = max(1.4826 * np.nanmedian(np.abs(np.diff(a[np.isfinite(a).all(1)], axis=0))) / np.sqrt(2), 0.05)
    Rm = sm ** 2 * np.eye(2); Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    w_all = (gy - bias) @ R.T
    for seg in _segments(t, g, max_gap=max_gap):
        idx = np.arange(seg[0], seg[-1] + 1); m = len(idx); ok = np.isfinite(a[idx]).all(1)
        w = np.column_stack([np.interp(t[idx], ti + lag, w_all[:, k]) for k in range(3)])
        xs = np.zeros((m, 4)); Ps = np.zeros((m, 4, 4)); xp = np.zeros((m, 4)); Pp = np.zeros((m, 4, 4)); Fs = np.zeros((m, 4, 4))
        x = np.array([a[idx[0], 0], a[idx[0], 1], 0, 0]); P = np.diag([sm ** 2, sm ** 2, 1e4, 1e4])
        for j in range(m):
            if j:
                d = t[idx[j]] - t[idx[j - 1]]
                gd = _dir_from_angles(x[0], x[1]); hv = np.degrees(np.cross(np.radians(w[j]), gd))   # deg/s tangent
                xz = gd[0] ** 2 + gd[2] ** 2
                daz = np.degrees((gd[2] * np.radians(hv[0]) - gd[0] * np.radians(hv[2])) / xz) if xz > 1e-9 else 0
                delv = np.degrees((np.radians(hv[1]) * xz - gd[1] * (gd[0] * np.radians(hv[0]) + gd[2] * np.radians(hv[2]))) / np.sqrt(xz)) if xz > 1e-9 else 0
                Fm = np.array([[1, 0, d, 0], [0, 1, 0, d], [0, 0, 1, 0], [0, 0, 0, 1]], float)
                x = Fm @ x - np.array([daz, delv, 0, 0]) * d
                Q = np.zeros((4, 4)); q = sigma_u ** 2
                Q[np.ix_([0, 2], [0, 2])] = q * np.array([[d ** 3 / 3, d ** 2 / 2], [d ** 2 / 2, d]])
                Q[np.ix_([1, 3], [1, 3])] = q * np.array([[d ** 3 / 3, d ** 2 / 2], [d ** 2 / 2, d]])
                P = Fm @ P @ Fm.T + Q
            else:
                Fm = np.eye(4)
            xp[j], Pp[j], Fs[j] = x, P, Fm
            if ok[j]:
                y = a[idx[j]] - Hm @ x; Sg = Hm @ P @ Hm.T + Rm; K = P @ Hm.T @ np.linalg.inv(Sg)
                x = x + K @ y; P = (np.eye(4) - K @ Hm) @ P
            xs[j], Ps[j] = x, P
        for j in range(m - 2, -1, -1):                                   # RTS (control term cancels in the gain form)
            C = Ps[j] @ Fs[j + 1].T @ np.linalg.inv(Pp[j + 1])
            xs[j] = xs[j] + C @ (xs[j + 1] - xp[j + 1]); Ps[j] = Ps[j] + C @ (Ps[j + 1] - Pp[j + 1]) @ C.T
        out[idx] = np.hypot(xs[:, 2] * np.cos(np.radians(xs[:, 1])), xs[:, 3])
    out[~np.isfinite(g).all(1)] = np.nan
    return out


# ====================================================================== label-free plausibility (P)
def plausibility(t, g, lab, W):
    """World-referenced gaze speed inside fixations (lower = more plausible) and saccade main sequence."""
    fixW = W[(lab == F) & np.isfinite(W)]
    v = vel_median_adjacent(t, g); amp, pk = [], []
    for a, b, c in runs(lab):
        if c == S and a > 0 and b < len(t) and np.isfinite(g[a - 1]).all() and np.isfinite(g[b]).all() and b - a <= 10:
            amp.append(pb.ang(g[a - 1], g[b])); pk.append(np.nanmax(v[a:b]) if np.isfinite(v[a:b]).any() else np.nan)
    amp, pk = np.array(amp), np.array(pk); k = np.isfinite(pk) & (amp > 0.5)
    from scipy.stats import spearmanr
    rho = spearmanr(amp[k], pk[k]).statistic if k.sum() > 20 else np.nan
    return dict(fixW_median=float(np.median(fixW)) if len(fixW) else np.nan,
                fixW_over50=float(np.mean(fixW > 50)) if len(fixW) else np.nan,
                main_seq_rho=float(rho), n_sacc=int(k.sum()))


# ====================================================================== synthetic ground truth (A)
def _rotvec_to_mat(r):
    th = np.linalg.norm(r)
    if th < 1e-12: return np.eye(3)
    k = r / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def synthesize(t, ti, gy, R, lag, ok_mask, noise_deg, rng, fix_durs, max_ecc=30.0):
    """Synthetic recording on a real time base and real head motion.
    World gaze alternates fixations (durations drawn from the recording's Pro Lab fixations) and saccades
    (amplitude 2-20 deg, duration 2.2*A+21 ms, smooth profile). Eye-in-head = head^T * world gaze, so every
    fixation during head motion contains perfect compensation (VOR). A saccade back towards the centre is forced
    when eye-in-head eccentricity exceeds max_ecc. Gaussian angular noise and the real loss mask are added.
    Ground truth: F (world gaze still, incl. VOR), S (saccade), N (lost)."""
    w = (gy - eh.gyro_bias(gy)) @ R.T
    wt = np.column_stack([np.interp(t, ti + lag, w[:, k]) for k in range(3)])
    Hh = np.eye(3); n = len(t); gh = np.zeros((n, 3)); lab = np.full(n, F)
    gw = np.array([0., 0., 1.]); k = 0
    while k < n:
        dur = float(rng.choice(fix_durs)); end_t = t[k] + dur
        while k < n and t[k] < end_t:                                   # fixation
            if k: Hh = Hh @ _rotvec_to_mat(np.radians(wt[k]) * (t[k] - t[k - 1]))
            e = Hh.T @ gw; gh[k] = e; lab[k] = F
            if np.degrees(np.arccos(np.clip(e[2], -1, 1))) > max_ecc: k += 1; break
            k += 1
        if k >= n: break
        A = float(np.clip(rng.gamma(2.0, 4.0), 2, 20)); D = (2.2 * A + 21) / 1000
        cur = Hh @ np.array([0., 0., 1.])                                # head-forward direction in world
        ax = np.cross(gw, cur); ax = ax / np.linalg.norm(ax) if np.linalg.norm(ax) > 1e-6 else np.cross(gw, [0, 1, 0])
        ax = ax / np.linalg.norm(ax)
        ang = np.radians(rng.uniform(-60, 60)); rot = _rotvec_to_mat(cur * ang)  # direction roughly towards centre
        ax = rot @ ax; g0 = gw.copy(); g1 = _rotvec_to_mat(ax * np.radians(A)) @ g0
        t0 = t[k]
        while k < n and t[k] < t0 + D:                                  # saccade
            if k: Hh = Hh @ _rotvec_to_mat(np.radians(wt[k]) * (t[k] - t[k - 1]))
            s = (t[k] - t0) / D; s = 0.5 - 0.5 * np.cos(np.pi * s)
            gcur = _rotvec_to_mat(ax * np.radians(A) * s) @ g0
            gh[k] = Hh.T @ gcur; lab[k] = S; k += 1
        gw = g1
    noise = rng.normal(0, np.radians(noise_deg), (n, 2))
    az = np.arctan2(gh[:, 0], gh[:, 2]) + noise[:, 0]; el = np.arcsin(np.clip(gh[:, 1], -1, 1)) + noise[:, 1]
    gn = np.column_stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    keep = np.asarray(ok_mask[:n]) if ok_mask is not None else np.ones(n, bool)
    gn[~keep] = np.nan; lab[~keep] = N
    return gn, lab


# ====================================================================== sequence neural networks (PyTorch)
def torch_available():
    try:
        import torch  # noqa
        return True
    except Exception:
        return False


def torch_device(prefer_gpu=True):
    """'cuda' when a CUDA build of PyTorch sees a GPU, else 'cpu'."""
    import torch
    return "cuda" if prefer_gpu and torch.cuda.is_available() else "cpu"


def seq_features(t, g, W=None, kf_speed=None):
    ok = np.isfinite(g).all(1)
    cols = [vel_adjacent(t, g), vel_median_adjacent(t, g), pb.vel_central(t, g)]
    cols.append(np.gradient(np.nan_to_num(cols[1]), t))
    cols.append(ok.astype(float))
    if kf_speed is not None: cols.append(kf_speed)
    if W is not None: cols.append(W)
    X = np.column_stack(cols)
    X = np.where(np.isfinite(X), X, 0.0)
    X[:, :4] = np.sign(X[:, :4]) * np.log1p(np.abs(X[:, :4]))
    if kf_speed is not None: X[:, 5] = np.log1p(np.abs(X[:, 5]))
    if W is not None: X[:, -1] = np.log1p(np.abs(X[:, -1]))
    return X.astype(np.float32)


def train_seq(Xs, ys, Ws, arch="cnn_blstm", hidden=32, win=128, epochs=12, lam=0.0, tau=60.0, seed=20261215, lr=2e-3, verbose=False, device=None, batch=64):
    """arch: 'cnn_blstm' (Startsev et al. 2019 style), 'bigru', 'blstm'.
    Loss = cross-entropy against Pro Lab labels (F/S/U; lost samples ignored)
         + lam * mean( p_fix * softplus((W - tau)/10) ): a physical penalty for calling a sample a fixation
           while world-referenced gaze moves fast (W from the IMU). lam = 0 is the purely data-driven model."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device or torch_device())
    nf = Xs[0].shape[1]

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

    def windows(X, y, Wv):
        xs, ys_, ws = [], [], []
        for s in range(0, len(X) - win + 1, win // 2):
            xs.append(X[s:s + win]); ys_.append(y[s:s + win]); ws.append(Wv[s:s + win])
        return np.stack(xs), np.stack(ys_), np.stack(ws)

    parts = [windows(X, y, (np.nan_to_num(Wv, nan=0.0) if Wv is not None else np.zeros(len(X)))) for X, y, Wv in zip(Xs, ys, Ws)]
    Xw = torch.tensor(np.concatenate([p[0] for p in parts])).to(dev); yw = np.concatenate([p[1] for p in parts])
    Ww = torch.tensor(np.concatenate([p[2] for p in parts]).astype(np.float32)).to(dev)
    yt = torch.tensor(np.where(yw == N, -100, yw), dtype=torch.long).to(dev)
    cnt = np.bincount(yw[yw != N].ravel(), minlength=3).astype(float); wcls = torch.tensor((cnt.sum() / (3 * np.maximum(cnt, 1))) ** 0.5, dtype=torch.float32).to(dev)
    net = Net().to(dev); opt = torch.optim.Adam(net.parameters(), lr=lr); ce = nn.CrossEntropyLoss(weight=wcls, ignore_index=-100)
    n = len(Xw); perm = np.random.permutation(n); nval = max(n // 10, 1); va, tr = perm[:nval], perm[nval:]
    best, state = np.inf, None
    for ep in range(epochs):
        net.train(); np.random.shuffle(tr)
        for b in range(0, len(tr), batch):
            i = torch.as_tensor(tr[b:b + batch], device=dev); logit = net(Xw[i]); loss = ce(logit.reshape(-1, 3), yt[i].reshape(-1))
            if lam > 0:
                p_fix = torch.softmax(logit, -1)[..., F]
                loss = loss + lam * (p_fix * nn.functional.softplus((Ww[i] - tau) / 10)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vi = torch.as_tensor(va, device=dev); lv = ce(net(Xw[vi]).reshape(-1, 3), yt[vi].reshape(-1)).item()
        if verbose: print(f"  epoch {ep}: val CE {lv:.4f}")
        if lv < best: best, state = lv, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state); net.device_ = dev
    return net


def predict_seq(net, X, win=128, chunk=512):
    """Overlapping windows (half overlap), softmax averaged per sample; windows sent in chunks (GPU or CPU)."""
    import torch
    dev = getattr(net, "device_", torch.device("cpu"))
    out = np.zeros((len(X), 3), np.float32); cnt = np.zeros(len(X))
    if len(X) < win:
        Xp = np.zeros((win, X.shape[1]), np.float32); Xp[:len(X)] = X
        net.eval()
        with torch.no_grad():
            p = torch.softmax(net(torch.tensor(Xp[None], device=dev)), -1)[0].cpu().numpy()
        return p[:len(X)].argmax(1)
    starts = sorted(set(list(range(0, len(X) - win + 1, win // 2)) + [len(X) - win]))
    net.eval()
    with torch.no_grad():
        for c in range(0, len(starts), chunk):
            ss = starts[c:c + chunk]
            xb = torch.tensor(np.stack([X[s:s + win] for s in ss]), device=dev)
            pb_ = torch.softmax(net(xb), -1).cpu().numpy()
            for s, p in zip(ss, pb_):
                out[s:s + win] += p; cnt[s:s + win] += 1
    return out.argmax(1)
