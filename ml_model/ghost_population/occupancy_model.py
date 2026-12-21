"""
Part 2 & 3 (Upgraded): Ecological-Physics Generative Royle-Link Dynamic Occupancy HMM (100% Offline).
- Separate generative p11(x) and p10(x) models with physics interaction terms (C=0.8)
- Conditioned continuous score & log1p(event_count) Gaussian log-density ratios
- Inhomogeneous habitat-delta conditioned Markov transitions (W0 -> W1 -> W2 -> W3)
- 5-fold GroupKFold (grouped by site_id) on 60 CAL sites with zero BLIND leakage
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_model.ghost_population.hygiene import WAVE_ORDER, load_and_clean_campaign, save_clean_cache

warnings.filterwarnings("ignore", category=FutureWarning)


def _safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p_clip = np.clip(p, eps, 1.0 - eps)
    return logit(p_clip)


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def _eval_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    p = np.clip(y_prob, 1e-5, 1.0 - 1e-5)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
        "brier_score": round(float(brier_score_loss(y_true, p)), 4),
        "log_loss": round(float(log_loss(y_true, p)), 4),
        "ece": round(_compute_ece(y_true, p, n_bins=10), 4),
        "accuracy_at_0_5": round(float(accuracy_score(y_true, (p >= 0.5).astype(int))), 4),
    }


def _fit_score_density_params(
    scores: np.ndarray,
    det: np.ndarray,
    is_f2: np.ndarray,
    y_occ: np.ndarray,
) -> Dict[Tuple[int, int, int], Tuple[float, float]]:
    """Fit Gaussian (mu, sigma) per (occupied, det, is_f2) on training active surveys."""
    params: Dict[Tuple[int, int, int], Tuple[float, float]] = {}
    for occ_val in (0, 1):
        occ_mask = (y_occ == occ_val) & (~np.isnan(scores))
        g_scores = scores[occ_mask]
        g_mu = float(np.mean(g_scores)) if len(g_scores) else 0.5
        g_sd = max(0.05, float(np.std(g_scores)) if len(g_scores) else 0.2)
        for d_val in (0, 1):
            for f2_val in (0, 1):
                m = occ_mask & (det == d_val) & (is_f2 == f2_val)
                if int(m.sum()) >= 10:
                    mu = float(np.mean(scores[m]))
                    sd = max(0.03, float(np.std(scores[m])))
                else:
                    mu, sd = g_mu, g_sd
                params[(occ_val, d_val, f2_val)] = (mu, sd)
    return params


def _eval_score_llr(
    scores: np.ndarray,
    det: np.ndarray,
    is_f2: np.ndarray,
    params: Dict[Tuple[int, int, int], Tuple[float, float]],
) -> np.ndarray:
    """Compute 0.5 * Gaussian log-density ratio clipped to [-2.5, 2.5]."""
    out = np.zeros(len(scores), dtype=np.float64)
    valid = ~np.isnan(scores)
    for d_val in (0, 1):
        for f2_val in (0, 1):
            m = valid & (det == d_val) & (is_f2 == f2_val)
            if not np.any(m):
                continue
            mu1, sd1 = params[(1, d_val, f2_val)]
            mu0, sd0 = params[(0, d_val, f2_val)]
            s = scores[m]
            llr = np.log(sd0 / sd1) + 0.5 * (((s - mu0) / sd0) ** 2 - ((s - mu1) / sd1) ** 2)
            out[m] = np.clip(0.5 * llr, -2.5, 2.5)
    return out


def _fit_event_density_params(
    events: np.ndarray,
    det: np.ndarray,
    is_f2: np.ndarray,
    y_occ: np.ndarray,
) -> Dict[Tuple[int, int], Tuple[float, float]]:
    """Fit Gaussian (mu, sigma) on log1p(event_count) conditioned on (det == 1, is_f2) per occ."""
    params: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for occ_val in (0, 1):
        base = (y_occ == occ_val) & (det == 1) & (~np.isnan(events))
        g_vals = np.log1p(np.maximum(0.0, events[base]))
        g_mu = float(np.mean(g_vals)) if len(g_vals) else 0.7
        g_sd = max(0.08, float(np.std(g_vals)) if len(g_vals) else 0.5)
        for f2_val in (0, 1):
            m = base & (is_f2 == f2_val)
            if int(m.sum()) >= 10:
                vals = np.log1p(np.maximum(0.0, events[m]))
                mu = float(np.mean(vals))
                sd = max(0.05, float(np.std(vals)))
            else:
                mu, sd = g_mu, g_sd
            params[(occ_val, f2_val)] = (mu, sd)
    return params


def _eval_event_llr(
    events: np.ndarray,
    det: np.ndarray,
    is_f2: np.ndarray,
    params: Dict[Tuple[int, int], Tuple[float, float]],
) -> np.ndarray:
    """Compute 0.5 * Gaussian log-density ratio on log1p(event_count) when det==1, clipped [-2.5, 2.5]."""
    out = np.zeros(len(events), dtype=np.float64)
    valid = (det == 1) & (~np.isnan(events))
    for f2_val in (0, 1):
        m = valid & (is_f2 == f2_val)
        if not np.any(m):
            continue
        mu1, sd1 = params[(1, f2_val)]
        mu0, sd0 = params[(0, f2_val)]
        x = np.log1p(np.maximum(0.0, events[m]))
        llr = np.log(sd0 / sd1) + 0.5 * (((x - mu0) / sd0) ** 2 - ((x - mu1) / sd1) ** 2)
        out[m] = np.clip(0.5 * llr, -2.5, 2.5)
    return out


def _serialize_det_pipe(pipe: Pipeline, num_cols: List[str], cat_cols: List[str]) -> Dict[str, Any]:
    """Export fitted detection Pipeline (StandardScaler + OneHotEncoder + LogisticRegression) to JSON."""
    prep: ColumnTransformer = pipe.named_steps["prep"]
    clf: LogisticRegression = pipe.named_steps["clf"]
    scaler: StandardScaler = prep.named_transformers_["num"]
    ohe: OneHotEncoder = prep.named_transformers_["cat"]
    return {
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "ohe_categories": [c.tolist() for c in ohe.categories_],
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
    }


def eval_serialized_det_pipe(model_json: Dict[str, Any], row_dict: Dict[str, Any]) -> float:
    """Evaluate a JSON-serialized detection LogisticRegression pipeline on a single survey dict."""
    num_vals = np.array([float(row_dict[c]) for c in model_json["num_cols"]], dtype=np.float64)
    mean = np.array(model_json["scaler_mean"], dtype=np.float64)
    scale = np.array(model_json["scaler_scale"], dtype=np.float64)
    x_num = (num_vals - mean) / np.where(scale == 0, 1.0, scale)

    cat_parts: List[np.ndarray] = []
    for col, cats in zip(model_json["cat_cols"], model_json["ohe_categories"]):
        vec = np.zeros(len(cats), dtype=np.float64)
        val = str(row_dict[col])
        if val in cats:
            vec[cats.index(val)] = 1.0
        cat_parts.append(vec)

    x_all = np.concatenate([x_num] + cat_parts)
    coef = np.array(model_json["coef"], dtype=np.float64)
    logit_val = float(np.dot(coef, x_all) + model_json["intercept"])
    return float(np.clip(expit(logit_val), 1e-4, 1.0 - 1e-4))


def _forward_backward_inhomogeneous(
    psi0_logits: np.ndarray,
    llr_matrix: np.ndarray,
    phi_mat: np.ndarray,
    gamma_mat: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Exact inhomogeneous Forward-Backward HMM across 4 waves (W0..W3)."""
    n, T = llr_matrix.shape
    emit = np.zeros((n, T, 2), dtype=np.float64)
    emit[:, 0, 1] = psi0_logits + alpha * llr_matrix[:, 0]
    for t in range(1, T):
        emit[:, t, 1] = alpha * llr_matrix[:, t]

    phi = np.clip(phi_mat, 1e-5, 1.0 - 1e-5)
    gam = np.clip(gamma_mat, 1e-5, 1.0 - 1e-5)
    log_T = np.zeros((n, T - 1, 2, 2), dtype=np.float64)
    log_T[:, :, 0, 0] = np.log(1.0 - gam)
    log_T[:, :, 0, 1] = np.log(gam)
    log_T[:, :, 1, 0] = np.log(1.0 - phi)
    log_T[:, :, 1, 1] = np.log(phi)

    log_alpha = np.zeros((n, T, 2), dtype=np.float64)
    log_alpha[:, 0, :] = emit[:, 0, :]
    for t in range(1, T):
        for curr in (0, 1):
            v0 = log_alpha[:, t - 1, 0] + log_T[:, t - 1, 0, curr]
            v1 = log_alpha[:, t - 1, 1] + log_T[:, t - 1, 1, curr]
            m = np.maximum(v0, v1)
            log_alpha[:, t, curr] = emit[:, t, curr] + m + np.log(np.exp(v0 - m) + np.exp(v1 - m))

    log_beta = np.zeros((n, T, 2), dtype=np.float64)
    for t in range(T - 2, -1, -1):
        for prev in (0, 1):
            v0 = log_T[:, t, prev, 0] + emit[:, t + 1, 0] + log_beta[:, t + 1, 0]
            v1 = log_T[:, t, prev, 1] + emit[:, t + 1, 1] + log_beta[:, t + 1, 1]
            m = np.maximum(v0, v1)
            log_beta[:, t, prev] = m + np.log(np.exp(v0 - m) + np.exp(v1 - m))

    log_post = log_alpha + log_beta
    diff = np.clip(log_post[:, :, 1] - log_post[:, :, 0], -30.0, 30.0)
    return expit(diff)


def _load_cleaned_tables(cache_dir: Path) -> Dict[str, pd.DataFrame]:
    req_files = [
        "sites.parquet",
        "species.parquet",
        "surveys.parquet",
        "habitat_by_wave.parquet",
        "detector_outputs.parquet",
        "reference_occupancy.parquet",
    ]
    if all((cache_dir / f).exists() for f in req_files):
        return {f.replace(".parquet", ""): pd.read_parquet(cache_dir / f) for f in req_files}

    raw_dir = cache_dir.parent
    res = load_and_clean_campaign(raw_dir)
    save_clean_cache(res, cache_dir)
    return {k: res[k] for k in ("sites", "species", "surveys", "habitat_by_wave", "detector_outputs", "reference_occupancy")}


def run_occupancy_pipeline(
    cache_dir: str | Path = "data/ghost_population/cleaned",
) -> Dict[str, Any]:
    """
    Fit 5-fold GroupKFold Ecological-Physics Generative Royle-Link Dynamic HMM on CAL sites,
    calibrate with Temperature Scaling, and predict on all 4,800 (site, species, wave) cells.
    """
    cdir = Path(cache_dir)
    tbls = _load_cleaned_tables(cdir)
    sites = tbls["sites"]
    species = tbls["species"]
    surveys = tbls["surveys"]
    habitat = tbls["habitat_by_wave"]
    detector = tbls["detector_outputs"]
    ref_occ = tbls["reference_occupancy"]

    cal_site_set = set(sites.loc[sites["split"] == "CAL", "site_id"])
    blind_site_set = set(sites.loc[sites["split"] == "BLIND", "site_id"])
    assert len(cal_site_set) == 60 and len(blind_site_set) == 60
    assert set(ref_occ["site_id"]).issubset(cal_site_set), "Leakage guard failed!"

    waves_df = pd.DataFrame({"wave": WAVE_ORDER, "wave_idx": [0, 1, 2, 3]})
    grid = (
        sites[["site_id", "region", "split", "elevation_m", "initial_canopy", "initial_isolation"]]
        .merge(species[["species_id", "guild", "audio_suitability", "camera_suitability", "conservation_weight"]], how="cross")
        .merge(waves_df, how="cross")
        .merge(
            habitat[["site_id", "wave", "canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]],
            on=["site_id", "wave"],
            how="left",
        )
        .merge(ref_occ.rename(columns={"occupied": "occupied_true"}), on=["site_id", "species_id", "wave"], how="left")
    )
    grid = grid.sort_values(["site_id", "species_id", "wave_idx"]).reset_index(drop=True)
    assert len(grid) == 4800

    # Habitat-delta transition features per (site_id, species_id)
    grid["d_canopy"] = grid.groupby(["site_id", "species_id"])["canopy_fraction"].diff().fillna(0.0)
    grid["d_disturbance"] = grid.groupby(["site_id", "species_id"])["disturbance_index"].diff().fillna(0.0)
    grid["d_fragmentation"] = grid.groupby(["site_id", "species_id"])["fragmentation"].diff().fillna(0.0)

    # Prepare survey-level table with ecological-physics features
    surv_full = (
        detector.merge(
            surveys[
                [
                    "survey_id",
                    "site_id",
                    "region",
                    "wave",
                    "modality",
                    "firmware",
                    "time_of_day",
                    "active_minutes",
                    "effort_fraction",
                    "is_sensor_outage",
                    "noise_index",
                    "obstruction_index",
                    "rain_index",
                ]
            ],
            on="survey_id",
            how="inner",
        )
        .merge(species[["species_id", "guild", "audio_suitability", "camera_suitability"]], on="species_id", how="left")
        .merge(ref_occ.rename(columns={"occupied": "occupied_true"}), on=["site_id", "species_id", "wave"], how="left")
    )

    surv_full["is_active_valid"] = (~surv_full["is_sensor_outage"]) & surv_full["reported_detection"].notna()
    surv_full["is_f2"] = (surv_full["firmware"] == "F2").astype(float)
    surv_full["is_audio"] = (surv_full["modality"] == "audio").astype(float)
    surv_full["effort_frac"] = surv_full["effort_fraction"]
    surv_full["log_effort"] = np.log(surv_full["effort_frac"] + 0.05)
    surv_full["modality_suitability"] = np.where(
        surv_full["is_audio"] == 1.0,
        surv_full["audio_suitability"],
        surv_full["camera_suitability"],
    )
    surv_full["audio_noise"] = surv_full["is_audio"] * surv_full["noise_index"]
    surv_full["cam_obstruct"] = (1.0 - surv_full["is_audio"]) * surv_full["obstruction_index"]
    surv_full["guild_tod"] = surv_full["guild"].astype(str) + "_" + surv_full["time_of_day"].astype(str)
    surv_full["sp_mod"] = surv_full["species_id"].astype(str) + "_" + surv_full["modality"].astype(str)
    surv_full["fw_mod"] = surv_full["firmware"].astype(str) + "_" + surv_full["modality"].astype(str)

    # Reliability context per (site_id, species_id, wave)
    surv_full["det_for_naive"] = np.where(surv_full["is_active_valid"], surv_full["reported_detection"], np.nan)
    surv_full["eff_for_mean"] = np.where(surv_full["is_active_valid"], surv_full["effort_fraction"], np.nan)
    ctx_agg = (
        surv_full.groupby(["site_id", "species_id", "wave"], as_index=False)
        .agg(
            n_active_surveys=("is_active_valid", "sum"),
            n_outage_surveys=("is_sensor_outage", "sum"),
            mean_effort_frac=("eff_for_mean", "mean"),
            f2_fraction=("is_f2", "mean"),
            naive_detection_rate=("det_for_naive", "mean"),
            naive_any_detected=("det_for_naive", "max"),
        )
    )
    ctx_agg["mean_effort_frac"] = ctx_agg["mean_effort_frac"].fillna(0.0)
    ctx_agg["naive_detection_rate"] = ctx_agg["naive_detection_rate"].fillna(0.0)
    ctx_agg["naive_any_detected"] = ctx_agg["naive_any_detected"].fillna(0.0)
    grid = grid.merge(ctx_agg, on=["site_id", "species_id", "wave"], how="left")

    # Feature lists
    eco_num = [
        "elevation_m",
        "initial_canopy",
        "initial_isolation",
        "canopy_fraction",
        "fragmentation",
        "disturbance_index",
        "water_availability",
        "audio_suitability",
        "camera_suitability",
    ]
    eco_cat = ["region", "species_id", "guild"]

    det_num = [
        "is_f2",
        "is_audio",
        "effort_frac",
        "log_effort",
        "noise_index",
        "obstruction_index",
        "rain_index",
        "modality_suitability",
        "audio_noise",
        "cam_obstruct",
    ]
    det_cat = ["time_of_day", "species_id", "guild", "guild_tod", "sp_mod", "fw_mod"]

    hab_num = [
        "canopy_fraction",
        "fragmentation",
        "disturbance_index",
        "water_availability",
        "elevation_m",
        "d_canopy",
        "d_disturbance",
        "d_fragmentation",
    ]
    hab_cat = ["guild", "species_id"]

    cal_mask = grid["split"] == "CAL"
    cal_grid = grid.loc[cal_mask].copy()
    gkf = GroupKFold(n_splits=5)

    oof_p_habitat = np.zeros(len(grid), dtype=np.float64)
    oof_p_static = np.zeros(len(grid), dtype=np.float64)
    oof_p_dynamic_raw = np.zeros(len(grid), dtype=np.float64)
    oof_total_llr = np.zeros(len(grid), dtype=np.float64)

    fold_dyn_logits_all = np.zeros((5, len(grid)), dtype=np.float64)
    fold_hab_all = np.zeros((5, len(grid)), dtype=np.float64)
    fold_stat_all = np.zeros((5, len(grid)), dtype=np.float64)
    fold_llr_all = np.zeros((5, len(grid)), dtype=np.float64)

    phis_mean, gammas_mean, fold_alphas = [], [], []
    serialized_folds: List[Dict[str, Any]] = []

    active_mask = surv_full["is_active_valid"].values
    grid_keys = grid[["site_id", "species_id", "wave"]]
    w0_mask_all = (grid["wave_idx"] == 0).values

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(cal_grid, cal_grid["occupied_true"], groups=cal_grid["site_id"])):
        tr_sites = set(cal_grid.iloc[tr_idx]["site_id"].unique())
        va_sites = set(cal_grid.iloc[va_idx]["site_id"].unique())
        assert len(tr_sites & va_sites) == 0

        tr_grid_mask = grid["site_id"].isin(tr_sites).values
        va_grid_mask = grid["site_id"].isin(va_sites).values

        # 1. Ecological Prior Models
        eco_pipe = Pipeline(
            [
                ("prep", ColumnTransformer([("num", StandardScaler(), eco_num + ["wave_idx"]), ("cat", OneHotEncoder(handle_unknown="ignore"), eco_cat)])),
                ("clf", LogisticRegression(C=0.8, max_iter=500)),
            ]
        )
        y_eco_tr = grid.loc[tr_grid_mask, "occupied_true"].astype(int).values
        eco_pipe.fit(grid.loc[tr_grid_mask, eco_num + ["wave_idx"] + eco_cat], y_eco_tr)
        psi_all = eco_pipe.predict_proba(grid[eco_num + ["wave_idx"] + eco_cat])[:, 1]
        psi_logits_all = _safe_logit(psi_all)

        w0_tr_mask = tr_grid_mask & w0_mask_all
        w0_pipe = Pipeline(
            [
                ("prep", ColumnTransformer([("num", StandardScaler(), eco_num), ("cat", OneHotEncoder(handle_unknown="ignore"), eco_cat)])),
                ("clf", LogisticRegression(C=0.8, max_iter=500)),
            ]
        )
        w0_pipe.fit(grid.loc[w0_tr_mask, eco_num + eco_cat], grid.loc[w0_tr_mask, "occupied_true"].astype(int).values)
        psi0_all = w0_pipe.predict_proba(grid.loc[w0_mask_all, eco_num + eco_cat])[:, 1]
        psi0_logits = _safe_logit(psi0_all)

        # 2. Generative Royle-Link Detection Models p11(x) and p10(x) with C=0.8
        tr_surv_mask = active_mask & surv_full["site_id"].isin(tr_sites).values
        tr_occ_vals = surv_full.loc[tr_surv_mask, "occupied_true"].astype(int).values
        tr_det_vals = surv_full.loc[tr_surv_mask, "reported_detection"].astype(int).values

        p11_pipe = Pipeline(
            [
                ("prep", ColumnTransformer([("num", StandardScaler(), det_num), ("cat", OneHotEncoder(handle_unknown="ignore"), det_cat)])),
                ("clf", LogisticRegression(C=0.8, max_iter=600)),
            ]
        )
        p10_pipe = Pipeline(
            [
                ("prep", ColumnTransformer([("num", StandardScaler(), det_num), ("cat", OneHotEncoder(handle_unknown="ignore"), det_cat)])),
                ("clf", LogisticRegression(C=0.8, max_iter=600)),
            ]
        )
        p11_pipe.fit(surv_full.loc[tr_surv_mask][tr_occ_vals == 1][det_num + det_cat], tr_det_vals[tr_occ_vals == 1])
        p10_pipe.fit(surv_full.loc[tr_surv_mask][tr_occ_vals == 0][det_num + det_cat], tr_det_vals[tr_occ_vals == 0])

        X_det_active = surv_full.loc[active_mask, det_num + det_cat]
        p11_act = np.clip(p11_pipe.predict_proba(X_det_active)[:, 1], 1e-4, 1.0 - 1e-4)
        p10_act = np.clip(p10_pipe.predict_proba(X_det_active)[:, 1], 1e-4, 1.0 - 1e-4)
        y_det_act = surv_full.loc[active_mask, "reported_detection"].astype(int).values
        f2_act = surv_full.loc[active_mask, "is_f2"].astype(int).values

        llr_det = np.where(
            y_det_act == 1,
            np.log(p11_act / p10_act),
            np.log((1.0 - p11_act) / (1.0 - p10_act)),
        )
        llr_det = np.clip(llr_det, -6.0, 6.0)

        # Conditioned continuous model_score & log1p(event_count) density ratios
        tr_f2_vals = surv_full.loc[tr_surv_mask, "is_f2"].astype(int).values
        score_params = _fit_score_density_params(
            surv_full.loc[tr_surv_mask, "model_score"].values.astype(np.float64),
            tr_det_vals,
            tr_f2_vals,
            tr_occ_vals,
        )
        llr_score = _eval_score_llr(
            surv_full.loc[active_mask, "model_score"].values.astype(np.float64),
            y_det_act,
            f2_act,
            score_params,
        )

        event_params = _fit_event_density_params(
            surv_full.loc[tr_surv_mask, "event_count"].values.astype(np.float64),
            tr_det_vals,
            tr_f2_vals,
            tr_occ_vals,
        )
        llr_evt = _eval_event_llr(
            surv_full.loc[active_mask, "event_count"].values.astype(np.float64),
            y_det_act,
            f2_act,
            event_params,
        )

        # Outage surveys remain 0.0
        surv_full["llr_v"] = 0.0
        surv_full.loc[active_mask, "llr_v"] = llr_det + llr_score + llr_evt
        llr_agg = surv_full.groupby(["site_id", "species_id", "wave"], as_index=False)["llr_v"].sum()
        llr_series = grid_keys.merge(llr_agg, on=["site_id", "species_id", "wave"], how="left")["llr_v"].fillna(0.0).values

        # 3. Inhomogeneous Habitat-Delta Markov Transitions (W0->W1->W2->W3)
        tr_occ_mat = grid.loc[tr_grid_mask, "occupied_true"].astype(int).values.reshape(-1, 4)
        prev_z = tr_occ_mat[:, :-1].ravel()
        curr_z = tr_occ_mat[:, 1:].ravel()

        tr_hab_df = grid.loc[tr_grid_mask & (grid["wave_idx"] > 0), hab_num + hab_cat]
        pers_pipe = Pipeline(
            [
                ("prep", ColumnTransformer([("num", StandardScaler(), hab_num), ("cat", OneHotEncoder(handle_unknown="ignore"), hab_cat)])),
                ("clf", LogisticRegression(C=0.8, max_iter=500)),
            ]
        )
        col_pipe = Pipeline(
            [
                ("prep", ColumnTransformer([("num", StandardScaler(), hab_num), ("cat", OneHotEncoder(handle_unknown="ignore"), hab_cat)])),
                ("clf", LogisticRegression(C=0.8, max_iter=500)),
            ]
        )
        pers_pipe.fit(tr_hab_df.iloc[prev_z == 1], curr_z[prev_z == 1])
        col_pipe.fit(tr_hab_df.iloc[prev_z == 0], curr_z[prev_z == 0])

        all_trans_hab = grid.loc[grid["wave_idx"] > 0, hab_num + hab_cat]
        phi_mat = pers_pipe.predict_proba(all_trans_hab)[:, 1].reshape(-1, 3)
        gamma_mat = col_pipe.predict_proba(all_trans_hab)[:, 1].reshape(-1, 3)
        phis_mean.append(float(phi_mat.mean()))
        gammas_mean.append(float(gamma_mat.mean()))

        tr_psi0_logits = psi0_logits[tr_grid_mask[w0_mask_all]]
        tr_llr_mat = llr_series[tr_grid_mask].reshape(-1, 4)
        tr_phi = phi_mat[tr_grid_mask[w0_mask_all]]
        tr_gam = gamma_mat[tr_grid_mask[w0_mask_all]]
        y_tr_flat = tr_occ_mat.ravel()

        best_loss = 1e9
        best_alpha = 0.85
        for a_cand in (0.65, 0.75, 0.85, 0.95):
            p_dyn_tr = _forward_backward_inhomogeneous(tr_psi0_logits, tr_llr_mat, tr_phi, tr_gam, a_cand)
            ll = float(log_loss(y_tr_flat, np.clip(p_dyn_tr.ravel(), 1e-5, 1 - 1e-5)))
            if ll < best_loss:
                best_loss = ll
                best_alpha = a_cand
        fold_alphas.append(best_alpha)

        p_dyn_all = _forward_backward_inhomogeneous(
            psi0_logits, llr_series.reshape(-1, 4), phi_mat, gamma_mat, best_alpha
        ).ravel()
        p_stat_all = expit(psi_logits_all + best_alpha * llr_series)

        fold_hab_all[fold_idx] = psi_all
        fold_stat_all[fold_idx] = p_stat_all
        fold_dyn_logits_all[fold_idx] = _safe_logit(p_dyn_all)
        fold_llr_all[fold_idx] = llr_series

        oof_p_habitat[va_grid_mask] = psi_all[va_grid_mask]
        oof_p_static[va_grid_mask] = p_stat_all[va_grid_mask]
        oof_p_dynamic_raw[va_grid_mask] = p_dyn_all[va_grid_mask]
        oof_total_llr[va_grid_mask] = llr_series[va_grid_mask]

        serialized_folds.append(
            {
                "alpha": best_alpha,
                "p11": _serialize_det_pipe(p11_pipe, det_num, det_cat),
                "p10": _serialize_det_pipe(p10_pipe, det_num, det_cat),
                "score_params": {f"{k[0]}_{k[1]}_{k[2]}": list(v) for k, v in score_params.items()},
                "event_params": {f"{k[0]}_{k[1]}": list(v) for k, v in event_params.items()},
            }
        )

    # 4. Post-Hoc Temperature Scaling on strict OOF CAL logits
    cal_y = grid.loc[cal_mask, "occupied_true"].astype(int).values
    cal_oof_logits = _safe_logit(oof_p_dynamic_raw[cal_mask])
    opt = minimize_scalar(
        lambda T: log_loss(cal_y, np.clip(expit(cal_oof_logits / T), 1e-6, 1 - 1e-6)),
        bounds=(0.4, 3.0),
        method="bounded",
    )
    temp_T = float(opt.x)

    fold_cal_probs = expit(fold_dyn_logits_all / temp_T)
    ens_mean_p = fold_cal_probs.mean(axis=0)
    ens_std_p = fold_cal_probs.std(axis=0)

    p_occupied = np.where(cal_mask.values, expit(_safe_logit(oof_p_dynamic_raw) / temp_T), ens_mean_p)
    p_occupied = np.clip(p_occupied, 1e-4, 1.0 - 1e-4)

    p_static_final = np.where(cal_mask.values, oof_p_static, fold_stat_all.mean(axis=0))
    p_hab_final = np.where(cal_mask.values, oof_p_habitat, fold_hab_all.mean(axis=0))
    total_llr_final = np.where(cal_mask.values, oof_total_llr, fold_llr_all.mean(axis=0))

    entropy = -(p_occupied * np.log2(p_occupied) + (1.0 - p_occupied) * np.log2(1.0 - p_occupied))
    variance = p_occupied * (1.0 - p_occupied)
    ci_low = np.clip(p_occupied - 1.645 * ens_std_p, 0.0, 1.0)
    ci_high = np.clip(p_occupied + 1.645 * ens_std_p, 0.0, 1.0)

    out_df = grid[
        [
            "site_id",
            "region",
            "split",
            "species_id",
            "guild",
            "conservation_weight",
            "wave",
            "wave_idx",
            "n_active_surveys",
            "n_outage_surveys",
            "mean_effort_frac",
            "f2_fraction",
            "naive_detection_rate",
            "naive_any_detected",
            "occupied_true",
        ]
    ].copy()
    out_df["p_occupied"] = np.round(p_occupied, 6)
    out_df["p_static"] = np.round(p_static_final, 6)
    out_df["p_habitat_prior"] = np.round(p_hab_final, 6)
    out_df["entropy"] = np.round(entropy, 6)
    out_df["variance"] = np.round(variance, 6)
    out_df["epistemic_std"] = np.round(ens_std_p, 6)
    out_df["ci_low"] = np.round(ci_low, 6)
    out_df["ci_high"] = np.round(ci_high, 6)
    out_df["total_llr"] = np.round(total_llr_final, 6)
    out_df.loc[out_df["split"] == "BLIND", "occupied_true"] = np.nan

    w0_p = out_df.loc[out_df["wave"] == "W0", ["site_id", "species_id", "p_occupied"]].rename(columns={"p_occupied": "p_occ_w0"})
    w3_p = out_df.loc[out_df["wave"] == "W3", ["site_id", "species_id", "p_occupied"]].rename(columns={"p_occupied": "p_occ_w3"})
    traj_probs = w0_p.merge(w3_p, on=["site_id", "species_id"])
    traj_probs["p_local_extinction"] = np.round(traj_probs["p_occ_w0"] * (1.0 - traj_probs["p_occ_w3"]), 6)
    traj_probs["p_colonization_gain"] = np.round((1.0 - traj_probs["p_occ_w0"]) * traj_probs["p_occ_w3"], 6)
    out_df = out_df.merge(traj_probs, on=["site_id", "species_id"], how="left")

    cal_out = out_df[out_df["split"] == "CAL"]
    y_cal = cal_out["occupied_true"].astype(int).values
    metrics_report = {
        "naive_baseline": _eval_metrics(y_cal, cal_out["naive_detection_rate"].values),
        "static_bayes": _eval_metrics(y_cal, cal_out["p_static"].values),
        "dynamic_hmm_calibrated": _eval_metrics(y_cal, cal_out["p_occupied"].values),
        "markov_parameters": {
            "persistence_rate": round(float(np.mean(phis_mean)), 4),
            "colonization_rate": round(float(np.mean(gammas_mean)), 4),
            "temperature_T": round(temp_T, 4),
            "mean_alpha": round(float(np.mean(fold_alphas)), 4),
        },
        "regional_trends": {
            "CAL": (
                cal_out.groupby(["region", "wave"], as_index=False)
                .agg(
                    naive_rate=("naive_detection_rate", "mean"),
                    model_predicted=("p_occupied", "mean"),
                    true_occupancy=("occupied_true", "mean"),
                )
                .round(4)
                .to_dict(orient="records")
            ),
            "BLIND": (
                out_df[out_df["split"] == "BLIND"]
                .groupby(["region", "wave"], as_index=False)
                .agg(
                    naive_rate=("naive_detection_rate", "mean"),
                    model_predicted=("p_occupied", "mean"),
                )
                .round(4)
                .to_dict(orient="records")
            ),
        },
    }

    out_df.to_parquet(cdir / "occupancy_posteriors.parquet", index=False)
    with open(cdir / "occupancy_validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2)
    with open(cdir / "royle_link_ensemble.json", "w", encoding="utf-8") as f:
        json.dump({"temperature_T": temp_T, "folds": serialized_folds}, f)

    return {
        "posteriors": out_df,
        "metrics": metrics_report,
    }
