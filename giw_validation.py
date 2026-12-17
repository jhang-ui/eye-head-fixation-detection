# -*- coding: utf-8 -*-
"""giw_validation — external validation on Gaze-in-Wild (Kothari et al. 2020, Sci Rep 10:2539).

Data (figshare project 74580, CC BY 4.0), unzipped under GIW_ROOT:
  11673696/  LabelData            PrIdx_<p>_TrIdx_<t>_Lbr_<l>.mat   hand labels, one file per labeller
  11673717/  ProcessData_cleaned  PrIdx_<p>_TrIdx_<t>.mat           signals used here
What the files hold (checked on several trials):
  * 300 Hz resampled signals (eye tracker 120 Hz). Everything here runs at 50 Hz (every 6th sample) so the
    detectors, parameters and CNC-trained models are applied unchanged.
  * ETG.EIHvector: eye-in-head unit vector, z forward. IMU.HeadPose: quaternion [w,x,y,z];
    GIWvector = R(q)^-1 * EIHvector (median error 0.001 deg), so head angular velocity in the eye frame
    follows from the quaternions; the true gyro->gaze mapping is the identity with zero lag.
  * ETG.Confidence < 0.3: not labelled and not scored (as in the paper).
  * Label codes (inferred from velocity, duration and task; check with label_sanity()):
        0 unlabelled, 1 stationary fixation (incl. rVOR), 2 gaze pursuit, 3 gaze shift (saccade),
        4 blink, 5 fixation under translation ("gaze following": tVOR/OKN)
  * Tasks: T1 indoor navigation (walking), T2 ball catching, T3 visual search (walking), T4 tea making.
Scoring uses unified_eval.score_unified. Scheme A: fixation (1,5) vs gaze shift (3), pursuit left out.
Scheme B: fixation (1,5) vs gaze shift + pursuit (2,3).
"""
import re, itertools, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot

import prolab_bench as pb
import eyehead_v52 as eh
import added_analysis as aa
import unified_eval as ue
from prolab_bench import F, S, U, N

PROC_ID, LABEL_ID = "11673717", "11673696"
SR, STEP = 300, 6
CODE = {0: "unlabelled", 1: "stationary fixation", 2: "gaze pursuit", 3: "gaze shift", 4: "blink", 5: "fixation under translation"}
TASK = {1: "indoor navigation", 2: "ball catching", 3: "visual search", 4: "tea making"}
FIX_CODES, SAC_CODES, PUR_CODES = (1, 5), (3,), (2,)
SCHEMES = {"A": dict(fix=FIX_CODES, non=SAC_CODES), "B": dict(fix=FIX_CODES, non=SAC_CODES + PUR_CODES)}
SCHEME_NAME = {"A": "fixation vs gaze shift (pursuit excluded)", "B": "fixation vs gaze shift + pursuit"}
I3 = np.eye(3)


# ====================================================================== files
def index(giw_root):
    rows = []
    for f in sorted((Path(giw_root) / LABEL_ID).glob("PrIdx_*_TrIdx_*_Lbr_*.mat")):
        p, t, l = map(int, re.findall(r"\d+", f.stem))
        proc = Path(giw_root) / PROC_ID / f"PrIdx_{p}_TrIdx_{t}.mat"
        rows.append(dict(P=p, T=t, Lbr=l, task=TASK.get(t, "?"), label_file=str(f), proc_file=str(proc), proc_exists=proc.exists()))
    return pd.DataFrame(rows)


def load_label(path):
    from scipy.io import loadmat
    d = loadmat(path, squeeze_me=True)["LabelData"]
    return np.asarray(d["Labels"].item()).ravel().astype(np.int16), float(d["perComplete"].item())


def load_codes(rows, n):
    out = {}
    for r in rows.itertuples():
        c = load_label(r.label_file)[0]
        if len(c) != n:
            print(f"  note: P{r.P} T{r.T} Lbr{r.Lbr}: {len(c)} labels for {n} samples (cut/padded)")
            c = np.r_[c, np.zeros(max(n - len(c), 0), c.dtype)][:n]
        out[int(r.Lbr)] = c
    return out


def load_trial(proc_file, cache_dir):
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    c = cache_dir / (Path(proc_file).stem + ".npz")
    if c.exists():
        z = np.load(c); return {k: z[k] for k in z.files}
    from scipy.io import loadmat
    pdat = loadmat(proc_file, squeeze_me=True, struct_as_record=False)["ProcessData"]
    out = dict(T=np.asarray(pdat.T, float).ravel(), eih=np.asarray(pdat.ETG.EIHvector, float),
               q=np.asarray(pdat.IMU.HeadPose, float), conf=np.asarray(pdat.ETG.Confidence, float).ravel(),
               giw_vel=np.asarray(pdat.GIW.GIW_Vel, float).ravel())
    np.savez_compressed(c, **out)
    return out


def body_rate(T, q):
    """Head angular velocity in the head (= eye-tracker) frame, deg/s, at sample midpoints."""
    qn = q / np.linalg.norm(q, axis=1, keepdims=True)
    Rwh = Rot.from_quat(qn[:, [1, 2, 3, 0]]).inv()
    rv = (Rwh[:-1].inv() * Rwh[1:]).as_rotvec()
    return (T[1:] + T[:-1]) / 2, np.degrees(rv / np.diff(T)[:, None])


def make_session(tr, codes_by_lbr, step=STEP, conf_thr=0.3, margin_s=2.0):
    """50 Hz, cropped to the labelled span + margin. g is NaN where confidence < conf_thr."""
    n = len(tr["T"]); anylab = np.zeros(n, bool)
    for c in codes_by_lbr.values(): anylab |= c > 0
    lo, hi = np.flatnonzero(anylab)[[0, -1]]
    m = int(margin_s * SR); lo, hi = max(lo - m, 0), min(hi + m, n - 1)
    idx = np.arange(lo, hi + 1, step)
    g = tr["eih"][idx] / np.linalg.norm(tr["eih"][idx], axis=1, keepdims=True)
    conf_ok = tr["conf"][idx] >= conf_thr; g = g.copy(); g[~conf_ok] = np.nan
    j0, j1 = max(lo - SR, 0), min(hi + SR, n - 1)
    ti, gy = body_rate(tr["T"][j0:j1 + 1], tr["q"][j0:j1 + 1])
    return dict(t=tr["T"][idx], g=g, ti=ti, gy=gy, codes={k: v[idx] for k, v in codes_by_lbr.items()},
                conf_ok=conf_ok, giw_vel=tr["giw_vel"][idx])


def gold(codes, conf_ok, scheme="A"):
    sc = SCHEMES[scheme]; out = np.full(len(codes), N)
    out[np.isin(codes, sc["fix"])] = F; out[np.isin(codes, sc["non"])] = S; out[~conf_ok] = N
    return out


def train_labels(codes, conf_ok):
    """For training on GIW: F (1,5), S (3), U = pursuit (2), N ignored."""
    y = np.full(len(codes), N)
    y[np.isin(codes, FIX_CODES)] = F; y[np.isin(codes, SAC_CODES)] = S; y[np.isin(codes, PUR_CODES)] = U; y[~conf_ok] = N
    return y


# ====================================================================== scoring
def class_rates(lab, codes, conf_ok):
    v = conf_ok & (lab != N)
    r = lambda cs: float(np.mean(lab[v & np.isin(codes, cs)] == F)) if (v & np.isin(codes, cs)).any() else np.nan
    return dict(fixrate_stationary=r((1,)), fixrate_translation=r((5,)), fixrate_shift=r((3,)), fixrate_pursuit=r((2,)))


def score_rows(sess, labs, key, schemes=("A", "B"), keep=None):
    """One row per detector x labeller x scheme. keep: optional mask of samples to score (missingness)."""
    rows = []
    for name, lab in labs.items():
        for lbr, codes in sess["codes"].items():
            cr = class_rates(lab, codes, sess["conf_ok"])
            for sch in schemes:
                gl = gold(codes, sess["conf_ok"], sch)
                if keep is not None: gl = np.where(keep, gl, N)
                rows.append(dict(**key, Lbr=lbr, algo=name, scheme=sch, **ue.score_unified(sess["t"], lab, gl), **cr))
    return rows


def p_rows(sess, labs, W, key, Wname="W"):
    """P20..P100 per detector on the samples each labeller labelled (codes 1,2,3,5, conf >= 0.3);
    the human labeller's own fixations give the reference row."""
    rows = []
    for lbr, codes in sess["codes"].items():
        lab_mask = sess["conf_ok"] & np.isin(codes, (1, 2, 3, 5)) & np.isfinite(W)
        human = np.where(np.isin(codes, FIX_CODES), F, S)
        for name, lab in list(labs.items()) + [("Human reference (GIW labels)", human)]:
            l2 = np.where(lab_mask, lab, N)
            rows.append(dict(**key, Lbr=lbr, algo=name, speed=Wname, **ue.p_metrics(l2, W, lab_mask)))
    return rows


def nested_units(df, metric, by=("algo", "scheme")):
    """labellers (and seeds) -> trial -> participant."""
    by = [b for b in by if b in df.columns]
    tr = df.groupby(by + ["P", "T"], as_index=False)[metric].mean()
    return tr, tr.groupby(by + ["P"], as_index=False)[metric].mean()


def summarize(df, metric="kappa", by=("algo", "scheme")):
    by = [b for b in by if b in df.columns]
    tr, pp = nested_units(df, metric, by)
    out = ue.summarize(pp, metric, ["P"], by).rename(columns={"n_units": "n_participants"})
    out["n_trials"] = out.apply(lambda r: int(((tr[by] == r[by].values).all(1)).sum()), axis=1)
    return out.sort_values(by[1:] + ["mean"], ascending=[True] * (len(by) - 1) + [False]).reset_index(drop=True)


def human_agreement(sess, key):
    rows = []
    for a, b in itertools.combinations(list(sess["codes"]), 2):
        for sch in SCHEMES:
            ga, gb = gold(sess["codes"][a], sess["conf_ok"], sch), gold(sess["codes"][b], sess["conf_ok"], sch)
            m = (ga != N) & (gb != N)
            rows.append(dict(**key, pair=f"{a}-{b}", scheme=sch, kappa=ue.kappa_bin(ga[m] == F, gb[m] == F), n=int(m.sum())))
    return rows


def label_sanity(sessions):
    rows = []
    for kk, s in sessions.items():
        ve = pb.vel_median_adjacent(s["t"], s["g"])
        for lbr, c in s["codes"].items():
            for code in range(6):
                m = c == code
                if not m.any(): continue
                d = [(b - a) * 20 for a, b, v in pb.runs(m.astype(int)) if v == 1]
                rows.append(dict(code=code, n=int(m.sum()), n_events=len(d), dur_ms=np.median(d), eih_speed=np.nanmedian(ve[m]),
                                 giw_speed=np.nanmedian(s["giw_vel"][m]), low_conf=float(np.mean(~s["conf_ok"][m]))))
    out = pd.DataFrame(rows).groupby("code").agg(samples=("n", "sum"), events=("n_events", "sum"), dur_ms=("dur_ms", "median"),
                                                eih_speed=("eih_speed", "median"), giw_speed=("giw_speed", "median"),
                                                low_conf=("low_conf", "median")).reset_index()
    out.insert(1, "assumed meaning", out.code.map(CODE))
    return out


# ====================================================================== detectors on a session
def run_all(sess, models=None, appendix=True, i2mc=True, g=None, gy=None, R=I3, lag=0.0, only=None):
    """Rule-based (fixed CNC parameters) + CNC-trained models, zero-shot. Returns labels, runtimes, speeds."""
    t = sess["t"]; g = sess["g"] if g is None else g; gy = sess["gy"] if gy is None else gy
    sp, tm = ue.speeds(t, g, sess["ti"], gy, R, lag)
    labs, rt = ue.rule_detectors(t, g, sp, tm, appendix=appendix, i2mc=i2mc, only=only)
    if models:
        l2, r2 = ue.learned_labels(models, t, g, sp, tm, which=only); labs.update(l2); rt.update(r2)
    return labs, rt, sp


# ====================================================================== GIW-retrained models (Exp. 4)
def folds(participants, k, seed=ue.SEED):
    ps = np.array(sorted(set(participants))); rng = np.random.default_rng(seed); rng.shuffle(ps)
    k = min(k, len(ps)); return [set(ps[i::k]) for i in range(k)]


def retrain_giw(sessions, spd, k=4, epochs=12, device=None, run_nn=True):
    """RF and the three CNN-BiLSTM configurations retrained on GIW labels, participant-grouped folds.
    Same features, same training code as the CNC models."""
    keys = list(sessions); rows = []
    Xrf = {kk: ue.rf_features(sessions[kk]["t"], sessions[kk]["g"]) for kk in keys}
    Xnn = {kk: ue.nn_features(sessions[kk]["t"], sessions[kk]["g"], spd[kk]["W"]) for kk in keys} if run_nn else {}
    for fo in folds([kk[0] for kk in keys], k):
        tr = [kk for kk in keys if kk[0] not in fo]; te = [kk for kk in keys if kk[0] in fo]
        ys = {kk: [train_labels(c, sessions[kk]["conf_ok"]) for c in sessions[kk]["codes"].values()] for kk in tr}
        rf = ue.train_rf([Xrf[kk] for kk in tr for _ in ys[kk]], [y for kk in tr for y in ys[kk]])
        for kk in te:
            s = sessions[kk]; rows += score_rows(s, {"RF": ue.rf_predict(rf, s["t"], s["g"], Xrf[kk])}, dict(P=kk[0], T=kk[1]))
        if run_nn:
            for name, lam in ue.NN_CFG.items():
                net = ue.train_nn([Xnn[kk] for kk in tr for _ in ys[kk]], [y for kk in tr for y in ys[kk]],
                                  [spd[kk]["W"] for kk in tr for _ in ys[kk]], lam, epochs=epochs, device=device)
                for kk in te:
                    s = sessions[kk]; rows += score_rows(s, {name: ue.nn_predict(net, s["t"], s["g"], Xnn[kk])}, dict(P=kk[0], T=kk[1]))
        print(f"  fold {sorted(int(p) for p in fo)} done", flush=True)
    return pd.DataFrame(rows).assign(training="GIW-retrained")


# ====================================================================== mapping and lag recovery
PERMS = eh.signed_perms()
ID_PERM = [j for j, R in enumerate(PERMS) if np.allclose(R, I3)][0]


def _best(cal):
    c = cal.dropna(subset=["med_GH"]); b = c.loc[c.med_GH.idxmin()]
    return int(b.perm), int(b.lag_ms), float(b.med_GH), float(c[c.perm != b.perm].med_GH.min())


def mapping_recovery(sess, key, R_true=np.diag([1., -1., -1.]), lag_true=0.08):
    t, g, ti, gy = sess["t"], sess["g"], sess["ti"], sess["gy"]
    cal0, _ = eh.calibrate(t, g, ti, gy)
    tests = [("as provided", cal0, I3, 0.0), ("scrambled", eh.calibrate(t, g, ti - lag_true, gy @ R_true)[0], R_true, lag_true)]
    h = len(t) // 2
    for nm, sl in (("first half", slice(0, h)), ("second half", slice(h, None))):
        tests.append((nm, eh.calibrate(t[sl], g[sl], ti, gy)[0], I3, 0.0))
    rows = []
    for nm, cal, Rt, lt in tests:
        if cal.med_GH.notna().sum() == 0: rows.append(dict(**key, test=nm)); continue
        bp, bl, bv, ov = _best(cal)
        rows.append(dict(**key, test=nm, best_perm_is_true=bool(np.allclose(PERMS[bp], Rt)), best_lag_ms=bl, true_lag_ms=round(lt * 1000),
                         objective_best=bv, objective_next_perm=ov, margin=ov - bv, n_pairs=int(cal.n.max())))
    return rows, cal0.assign(**key)


def perm_vs_kappa(sess, key, thr=50):
    t, g, ti, gy = sess["t"], sess["g"], sess["ti"], sess["gy"]; rows = []
    for j, R in enumerate(PERMS):
        W, _ = aa.world_speed(t, g, ti, gy, R, 0.0); lab = pb.ivt(t, g, W, thr=thr)
        ks = [ue.score_unified(t, lab, gold(c, sess["conf_ok"], "A"))["kappa"] for c in sess["codes"].values()]
        rows.append(dict(**key, perm=j, is_identity=j == ID_PERM, kappa=float(np.nanmean(ks))))
    return rows


def lag_sensitivity(sess, key, offsets_ms=range(-100, 101, 20), ekf_offsets_ms=(-80, -40, 0, 40, 80), thr=50):
    t, g, ti, gy = sess["t"], sess["g"], sess["ti"], sess["gy"]; rows = []
    for off in sorted(set(offsets_ms) | set(ekf_offsets_ms or ())):
        sp = {}
        if off in offsets_ms: sp["IMU-comp I-VT 50"] = aa.world_speed(t, g, ti, gy, I3, off / 1000)[0]
        if ekf_offsets_ms and off in ekf_offsets_ms: sp["EKF 50"] = aa.ekf_world(t, g, ti, gy, I3, off / 1000)
        for name, v in sp.items():
            lab = pb.ivt(t, g, v, thr=thr)
            ks = [ue.score_unified(t, lab, gold(c, sess["conf_ok"], "A"))["kappa"] for c in sess["codes"].values()]
            rows.append(dict(**key, algo=name, lag_error_ms=off, kappa=float(np.nanmean(ks))))
    return rows
