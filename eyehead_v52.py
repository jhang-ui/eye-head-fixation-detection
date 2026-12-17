# -*- coding: utf-8 -*-
"""eyehead_v52 — eye-head kinematics for Tobii Pro Glasses 3 raw data (v5.2).

Changes from v5.1 (see README):
  1. gyro-to-gaze axis mapping and IMU lag are estimated from the data (vestibulo-ocular relation) instead of
     assuming an identity matrix; the 8 core recordings all give diag(1, -1, -1).
  2. gyro bias is removed; gaze direction gets Tobii-style median-3 noise reduction; the eye-speed threshold can
     follow each recording's measured noise floor.
  3. fixation candidates use the full Tobii I-VT steps (merge 75 ms / 0.5 deg, discard < 60 ms, optional gap fill)
     or a Kalman/RTS speed; missing-data tests include the real loss pattern of the 54.8 % recording.
  4. transitions and entropy are computed on state episodes (self-transitions removed); lags use signed
     horizontal components, not speed magnitudes.
Statistics are descriptive: 3 operators, repeated recordings; no population inference.
"""
import gzip, hashlib, itertools, json, re, time
from pathlib import Path
import numpy as np, pandas as pd

from prolab_bench import (REC, read_raw, median3, ivt, gap_fill, kalman_rts, vel_median_adjacent, vel_adjacent,
                          events, runs, F)

# raw folder name -> anonymous recording ID, taken from the local recording map (prolab_bench.REC)
CORE = {Path(folder).name: rid for rid, (_, folder) in REC.items()}
STATE_NAMES = ["S0 both slow", "S1 eye-led", "S2 head-led", "S3 same direction", "S4 opposite direction",
               "S5 stabilisation candidate", "S6 other"]


# ------------------------------------------------------------------ inventory and cache
def find_recordings(raw_root):
    """Every folder under raw_root with a gazedata.gz; duplicates (same file content) are listed once."""
    raw_root = Path(raw_root); rows, seen = [], {}
    for p in sorted(raw_root.rglob("gazedata.gz")):
        folder = p.parent
        with open(p, "rb") as f: h = hashlib.md5(f.read(1 << 20)).hexdigest() + str(p.stat().st_size)
        m = re.search(r"(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z", folder.name)
        rid = CORE.get(folder.name) or (f"X{m.group(2)}{m.group(3)}{m.group(4)}{m.group(5)}" if m else folder.name)
        if h in seen:
            rows[seen[h]]["duplicates"] += 1; continue
        seen[h] = len(rows)
        rows.append(dict(id=rid, folder=str(folder.relative_to(raw_root)), core=folder.name in CORE,
                         has_imu=(folder / "imudata.gz").exists(), mb=round(p.stat().st_size / 1e6, 1), duplicates=0))
    inv = pd.DataFrame(rows)
    inv["id"] = inv["id"].where(~inv["id"].duplicated(keep=False), inv["id"] + "_" + inv.groupby("id").cumcount().astype(str))
    return inv.sort_values(["core", "id"], ascending=[False, True]).reset_index(drop=True)


def cache_recordings(inv, raw_root, cache_dir, overwrite=False):
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    for r in inv.itertuples():
        out = cache_dir / f"{r.id}.npz"
        if out.exists() and not overwrite: continue
        t0 = time.time(); t, g, ti, gy = read_raw(Path(raw_root) / r.folder)
        np.savez(out, t=t, g=g, ti=ti, gy=gy)
        print(f"{r.id}: {len(t)} gaze / {len(ti)} gyro samples ({time.time() - t0:.0f} s)", flush=True)


def load_cached(cache_dir, rid):
    z = np.load(Path(cache_dir) / f"{rid}.npz"); return z["t"], z["g"], z["ti"], z["gy"]


def imu_ok(ti, gy):
    return len(ti) > 1000 and bool(np.all(np.diff(ti) > 0)) and float(np.median(np.linalg.norm(gy, axis=1))) < 60


# ------------------------------------------------------------------ kinematics
def signed_perms():
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3))
            for i in range(3): R[i, p[i]] = s[i]
            if np.isclose(np.linalg.det(R), 1): out.append(R)
    return out


def gyro_bias(gy):
    w = np.linalg.norm(gy, axis=1); still = w < np.percentile(w, 20)
    return np.median(gy[still], 0)


def pairs(t, g, ti, gy, R, lag=0.0, bias=None, smooth=True, gap=0.035):
    """Per adjacent sample pair: mid time, mid direction, eye-in-head velocity e and head-induced velocity
    h = (R w) x g (deg/s, tangent to the gaze sphere). Pairs across gaps or outside the IMU range are dropped."""
    gg = median3(t, g, gap) if smooth else g
    ok = np.isfinite(gg).all(1); dt = np.diff(t); adj = ok[:-1] & ok[1:] & (dt > 0) & (dt <= gap)
    i = np.flatnonzero(adj); a, b = gg[i], gg[i + 1]; d = dt[i]; tm = (t[i] + t[i + 1]) / 2
    mid = a + b; mid /= np.linalg.norm(mid, axis=1, keepdims=True)
    e = np.degrees((b - a) / d[:, None]); e -= np.sum(e * mid, 1)[:, None] * mid
    w = gy - (bias if bias is not None else 0)
    inside = (tm >= ti[0] + lag) & (tm <= ti[-1] + lag)
    wi = np.column_stack([np.interp(tm, ti + lag, w[:, k]) for k in range(3)]) @ R.T
    h = np.degrees(np.cross(np.radians(wi), mid))
    return dict(i=i[inside], tm=tm[inside], mid=mid[inside], e=e[inside], h=h[inside], w=wi[inside])


def calibrate(t, g, ti, gy, lags=np.arange(-0.20, 0.201, 0.02)):
    """Score every signed axis permutation and lag by how well head rotation cancels eye-in-head motion
    during non-saccadic head turns (median |e+h|/|h|; the vestibulo-ocular relation makes this small)."""
    bias = gyro_bias(gy); res = []
    for j, R in enumerate(signed_perms()):
        for lag in lags:
            p = pairs(t, g, ti, gy, R, lag, bias)
            E, H = np.linalg.norm(p["e"], axis=1), np.linalg.norm(p["h"], axis=1)
            G = np.linalg.norm(p["e"] + p["h"], axis=1); k = (H >= 15) & (E < 80)
            res.append(dict(perm=j, lag_ms=round(lag * 1000), med_GH=float(np.median(G[k] / H[k])) if k.sum() > 200 else np.nan, n=int(k.sum())))
    return pd.DataFrame(res), bias


def noise_floor(E, Wn):
    k = (Wn < 3) & (E < 100)
    med = float(np.median(E[k])); mad = float(1.4826 * np.median(np.abs(E[k] - med)))
    return med, mad


def kinematics(t, g, ti, gy, R, lag, bias, thr_e=10.0, thr_h=10.0, stab=0.3, align=0.5, smooth=True):
    p = pairs(t, g, ti, gy, R, lag, bias, smooth)
    e, h = p["e"], p["h"]; E, H = np.linalg.norm(e, axis=1), np.linalg.norm(h, axis=1); G = np.linalg.norm(e + h, axis=1)
    A = np.sum(e * h, 1) / np.where(E * H > 1e-8, E * H, np.nan)
    S = np.full(len(E), 6)
    S[(E < thr_e) & (H < thr_h)] = 0; S[(E >= thr_e) & (H < thr_h)] = 1; S[(E < thr_e) & (H >= thr_h)] = 2
    both = (E >= thr_e) & (H >= thr_h)
    S[both & (A >= align)] = 3; S[both & (A <= -align)] = 4; S[(H >= thr_h) & (G <= stab * H)] = 5
    mov = H >= thr_h
    out = dict(n_pairs=len(E), eye_speed=float(np.mean(E)), head_speed=float(np.mean(H)), gaze_speed=float(np.mean(G)),
               alignment=float(np.nanmean(A[both])) if both.any() else np.nan,
               compensation=float(np.mean(A[both] <= -align)) if both.any() else np.nan,
               same_direction=float(np.mean(A[both] >= align)) if both.any() else np.nan,
               stabilization=float(np.mean(G[mov] <= stab * H[mov])) if mov.any() else np.nan,
               median_G_over_H=float(np.median(G[mov] / H[mov])) if mov.any() else np.nan,
               head_share=float(np.mean(H / np.where(E + H > 0, E + H, np.nan))))
    for k in range(7): out[f"state_{k}"] = float(np.mean(S == k))
    return out, dict(p=p, E=E, H=H, G=G, A=A, S=S)


def episodes(t_mid, S, max_gap=0.035):
    """Run-length episodes; a new episode also starts after a time gap. Transitions exclude self-repeats."""
    brk = np.r_[True, (np.diff(S) != 0) | (np.diff(t_mid) > max_gap)]
    start = np.flatnonzero(brk); end = np.r_[start[1:], len(S)]
    ep = pd.DataFrame(dict(state=S[start], t0=t_mid[start], t1=t_mid[end - 1] + 0.02))
    ep["dur_ms"] = (ep.t1 - ep.t0) * 1000
    cont = np.r_[False, t_mid[start[1:]] - t_mid[end[:-1] - 1] <= max_gap]
    ep["continues"] = cont
    M = np.zeros((7, 7))
    s_prev, s_next = ep.state.to_numpy()[:-1], ep.state.to_numpy()[1:]
    ok = cont[1:] & (s_prev != s_next); np.add.at(M, (s_prev[ok], s_next[ok]), 1)
    return ep, M


def transition_entropy(M):
    tot = M.sum()
    if tot == 0: return np.nan
    pij = M / tot; pi = pij.sum(1); nz = pij > 0
    return float(-np.sum(pij[nz] * np.log2(pij[nz])) + np.sum(pi[pi > 0] * np.log2(pi[pi > 0])))


def yaw_components(p):
    """Signed horizontal (azimuthal) components of eye and head-induced velocity."""
    m = p["mid"]; u = np.column_stack([m[:, 2], np.zeros(len(m)), -m[:, 0]])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return np.sum(p["e"] * u, 1), np.sum(p["h"] * u, 1)


def signed_xcorr(t_mid, ey, hy, max_lag=10, max_gap=0.035, mask=None):
    """Correlation of eye yaw velocity at time k with head yaw velocity at k+lag, within continuous runs.
    Positive lag = head after eye. Negative r = opposite direction (compensation)."""
    seg = np.r_[0, np.cumsum(np.diff(t_mid) > max_gap)]
    keep = np.ones(len(ey), bool) if mask is None else mask
    out = []
    for lag in range(-max_lag, max_lag + 1):
        i = np.arange(max(0, -lag), min(len(ey), len(ey) - lag)); j = i + lag
        k = (seg[i] == seg[j]) & keep[i] & keep[j]
        r = np.corrcoef(ey[i[k]], hy[j[k]])[0, 1] if k.sum() > 100 else np.nan
        out.append(dict(lag_ms=lag * 20, r=r, n=int(k.sum())))
    return pd.DataFrame(out)


def trigger_average(t_mid, E, ey, hy, thr=100.0, pre=10, post=20, max_gap=0.035):
    """Eye and head yaw velocity around rapid eye movement onsets, signed so the eye moves in + direction."""
    seg = np.r_[0, np.cumsum(np.diff(t_mid) > max_gap)]
    on = np.flatnonzero((E[1:] >= thr) & (E[:-1] < thr)) + 1
    rows = []
    for k in on:
        if k - pre < 0 or k + post >= len(E) or seg[k - pre] != seg[k + post]: continue
        s = np.sign(ey[k]) or 1.0
        for d in range(-pre, post + 1): rows.append(dict(onset=k, lag_ms=d * 20, eye=s * ey[k + d], head=s * hy[k + d]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ missing data
def missing_runs(ok):
    return np.array([b - a for a, b, c in runs((~ok).astype(int)) if c == 1])


def make_mask(kind, n, valid, ok_ref, rng):
    """Boolean keep-mask: 'random' drops valid samples, 'block' drops runs drawn from the real gap-length
    distribution, 'transplant' copies the real loss pattern (random cyclic offset). All reach ok_ref.mean()."""
    target = ok_ref.mean()
    if kind == "transplant":
        return np.roll(ok_ref, rng.integers(len(ok_ref)))[np.arange(n) % len(ok_ref)]
    keep = np.ones(n, bool); n_drop = int(valid.sum() - target * n)
    if n_drop <= 0: return keep
    if kind == "random":
        keep[rng.choice(np.flatnonzero(valid), n_drop, replace=False)] = False; return keep
    lens = missing_runs(ok_ref); dropped = 0
    while dropped < n_drop:
        L = int(rng.choice(lens)); s = int(rng.integers(0, n - L))
        newly = valid[s:s + L] & keep[s:s + L]; keep[s:s + L] = False; dropped += int(newly.sum())
    return keep


def fixation_pipelines(t, g):
    """Fixation candidates (head-referenced, as Tobii Pro Lab) under four preprocessing choices."""
    return {"v5.1 (adjacent, no merge)": ivt(t, g, vel_adjacent(t, g), merge=False),
            "Tobii I-VT defaults": ivt(t, g, vel_median_adjacent(t, g)),
            "Tobii + 75 ms gap fill": ivt(t, gap_fill(t, g), vel_median_adjacent(t, gap_fill(t, g))),
            "Kalman/RTS speed": ivt(t, g, kalman_rts(t, g)[0])}


def mean_fix_ms(t, lab):
    ev = events(t, lab, F); return float(np.mean(np.diff(ev, axis=1)) * 1000) if len(ev) else np.nan
