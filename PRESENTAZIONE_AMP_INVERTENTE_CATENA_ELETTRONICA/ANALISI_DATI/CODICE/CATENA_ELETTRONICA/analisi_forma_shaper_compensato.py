from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist

from LabPhysicsTools import plot_typo
from componenti_catena import get_component_params
from waveform_sync_plot import DEFAULT_BASE_DIR

try:
  from iminuit import Minuit
  HAS_IMINUIT = True
except ImportError:
  HAS_IMINUIT = False

# Cartella dedicata al rumore di fondo della catena (uscita su Canale 2)
NOISE_DIR_DEFAULT = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "MISURE_UTILI_CATENA/stadio_finale_biased_rumore_catena_sample"
)


# =============================================================================
# 1. MODELLI ANALITICI PER IL FIT
# =============================================================================
def _linear_model(t: np.ndarray, b0: float, b1: float) -> np.ndarray:
  """Modello lineare per la baseline pre-impulso: V(t) = b0 + b1 * t."""
  return b0 + b1 * t


def _parabola_model(t: np.ndarray, c0: float, c1: float, c2: float) -> np.ndarray:
  """Modello parabolico locale nell'intorno del massimo."""
  return c0 + c1 * t + c2 * (t**2)


def _cubic_model(
    t: np.ndarray, c0: float, c1: float, c2: float, c3: float
) -> np.ndarray:
  """Modello polinomiale di terzo grado per picchi asimmetrici."""
  return c0 + c1 * t + c2 * (t**2) + c3 * (t**3)


def _lorentzian_model(
    t: np.ndarray, y0: float, amp: float, t_peak: float, gamma: float
) -> np.ndarray:
  """Modello lorentziano locale nell'intorno del massimo."""
  return y0 + amp / (1.0 + ((t - t_peak) / gamma) ** 2)


# =============================================================================
# 2. MINIMIZZAZIONE ESPLICITA DEL CHI-QUADRO (IMINUIT / LEAST_SQUARES + COV)
# =============================================================================
def minimize_chi2(
    model_fn: Callable[..., np.ndarray],
    x_data: np.ndarray,
    y_data: np.ndarray,
    sigma_y: np.ndarray | float,
    p0: list[float] | np.ndarray,
    bounds: tuple[list[float] | np.ndarray, list[float] | np.ndarray] | None = None,
    param_names: list[str] | None = None,
    prefer_iminuit: bool = True,
) -> dict[str, object]:
  """Minimizza esplicitamente chi^2(theta) = sum(((y - f(x; theta)) / sigma_y)^2).

  Usa `iminuit` (MIGRAD + HESSE) se installato e richiesto, altrimenti
  `scipy.optimize.least_squares` con calcolo analitico della matrice di
  covarianza (J^T J)^-1 senza riscalare per chi^2_rid (absolute_sigma=True).
  """
  x_arr = np.asarray(x_data, dtype=float)
  y_arr = np.asarray(y_data, dtype=float)
  sig_arr = (
      np.full_like(y_arr, float(sigma_y), dtype=float)
      if np.ndim(sigma_y) == 0
      else np.asarray(sigma_y, dtype=float)
  )
  if np.any(sig_arr <= 0.0) or not np.all(np.isfinite(sig_arr)):
    raise ValueError("Tutte le incertezze sigma_y devono essere finite e > 0.")

  p0_arr = np.asarray(p0, dtype=float)
  n_params = len(p0_arr)
  dof = max(len(y_arr) - n_params, 1)

  if prefer_iminuit and HAS_IMINUIT:
    names = param_names or [f"p{i}" for i in range(n_params)]

    def chi2_cost(*params: float) -> float:
      y_pred = model_fn(x_arr, *params)
      return float(np.sum(((y_arr - y_pred) / sig_arr) ** 2))

    m = Minuit(chi2_cost, *p0_arr, name=names)
    m.errordef = Minuit.LEAST_SQUARES  # errordef = 1.0 per chi^2
    if bounds is not None:
      lower, upper = bounds
      for idx, name in enumerate(names):
        lo = None if not np.isfinite(lower[idx]) else float(lower[idx])
        hi = None if not np.isfinite(upper[idx]) else float(upper[idx])
        m.limits[name] = (lo, hi)

    m.migrad()
    m.hesse()
    if not m.valid:
      m.simplex().migrad().hesse()

    popt = np.array([float(m.values[name]) for name in names], dtype=float)
    if m.covariance is not None:
      pcov = np.array(m.covariance, dtype=float)
    else:
      perr_fallback = np.array([float(m.errors[name]) for name in names], dtype=float)
      pcov = np.diag(perr_fallback**2)

    chi2_min = float(m.fval)
    optimizer_used = "iminuit (MIGRAD+HESSE)"
  else:
    def residuals_norm(params: np.ndarray) -> np.ndarray:
      return (y_arr - model_fn(x_arr, *params)) / sig_arr

    ls_bounds = (-np.inf, np.inf) if bounds is None else (
        np.asarray(bounds[0], dtype=float),
        np.asarray(bounds[1], dtype=float),
    )
    res_ls = least_squares(
        residuals_norm,
        x0=p0_arr,
        bounds=ls_bounds,
        method="trf",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    popt = np.asarray(res_ls.x, dtype=float)
    jac = np.asarray(res_ls.jac, dtype=float)
    jtj = jac.T @ jac
    try:
      pcov = np.linalg.inv(jtj)
    except np.linalg.LinAlgError:
      pcov = np.linalg.pinv(jtj)

    chi2_min = float(np.sum(res_ls.fun**2))
    optimizer_used = "scipy.least_squares (exact chi2)"

  perr = np.sqrt(np.maximum(np.diag(pcov), 0.0))
  chi2_red = float(chi2_min / dof)
  p_value = float(chi2_dist.sf(chi2_min, dof))

  return {
      "popt": popt,
      "pcov": pcov,
      "perr": perr,
      "chi2_min": chi2_min,
      "dof": dof,
      "chi2_red": chi2_red,
      "p_value": p_value,
      "optimizer": optimizer_used,
  }


# =============================================================================
# 3. LETTURA FILE RUMORE (CH2) E METADATI OSCILLOSCOPIO
# =============================================================================
def _load_scope_scales(meta_json: Path | None) -> dict[str, float]:
  """Legge vertical_scale (V/div) di CH1 e CH2 da metadata.json se presente."""
  scales = {"CH1": float("nan"), "CH2": float("nan")}
  if meta_json is None or not meta_json.exists():
    return scales
  try:
    data = json.loads(meta_json.read_text(encoding="utf-8"))
    traces = data.get("traces", {})
    for ch in ("CH1", "CH2"):
      if ch in traces and "vertical_scale" in traces[ch]:
        scales[ch] = float(traces[ch]["vertical_scale"])
  except Exception:
    pass
  return scales


def _load_ch2_series(csv_path: Path) -> np.ndarray:
  """Estrae i campioni numerici del Canale 2 (uscita) da waveforms.csv o F00xxCH2.CSV."""
  if csv_path.name.upper().endswith("CH2.CSV"):
    df_raw = pd.read_csv(csv_path, header=None)
    return pd.to_numeric(df_raw.iloc[:, 4], errors="coerce").dropna().to_numpy(dtype=float)

  df_n = pd.read_csv(csv_path)
  for col in ("CH2_V", "CH2", "ch2_v", "ch2", "V_out"):
    if col in df_n.columns:
      return pd.to_numeric(df_n[col], errors="coerce").dropna().to_numpy(dtype=float)

  num_cols = list(df_n.select_dtypes(include=[np.number]).columns)
  if len(num_cols) >= 2:
    return pd.to_numeric(df_n[num_cols[1]], errors="coerce").dropna().to_numpy(dtype=float)
  if len(num_cols) == 1:
    return pd.to_numeric(df_n[num_cols[0]], errors="coerce").dropna().to_numpy(dtype=float)
  return np.array([], dtype=float)


def _resolve_file(candidates: list[Path]) -> Path | None:
  for cand in candidates:
    if cand.exists() and cand.is_file():
      return cand
  return None


def _resolve_noise_csv(script_dir: Path, noise_dir: Path = NOISE_DIR_DEFAULT) -> Path | None:
  """Cerca il file di rumore (Canale 2) nella cartella dedicata o nei fallback."""
  candidates: list[Path] = []
  if noise_dir.exists():
    candidates.append(noise_dir / "waveforms.csv")
    candidates.extend(sorted(noise_dir.glob("*CH2.CSV")))
    candidates.extend(sorted(noise_dir.glob("*ch2*.csv")))

  candidates.extend([
      DEFAULT_BASE_DIR / "MISURE_UTILI_CATENA/rumore_catena/waveforms.csv",
      script_dir / "waveforms.csv",
      Path("waveforms.csv"),
  ])
  return _resolve_file(candidates)


def _estimate_noise_sigma(
    noise_csv: Path | None,
    n_avg: int = 1,
    use_mad: bool = False,
) -> tuple[float | None, str]:
  """Stima l'errore statistico verticale sigma_V su CH2, scalato per sqrt(n_avg)."""
  if noise_csv is None or not noise_csv.exists():
    return None, "file rumore AC non trovato"

  vals = _load_ch2_series(noise_csv)
  if len(vals) < 10:
    return None, f"pochi campioni validi su CH2 in {noise_csv.name}"

  if use_mad:
    med = float(np.median(vals))
    sigma_sample = float(1.4826 * np.median(np.abs(vals - med)))
    metric_name = "MAD"
  else:
    sigma_sample = float(np.std(vals, ddof=1))
    metric_name = "std"

  n_eff = max(int(n_avg), 1)
  sigma_scaled = sigma_sample / np.sqrt(n_eff)
  desc = (
      f"{noise_csv.parent.name}/{noise_csv.name} [CH2] "
      f"({metric_name}_sample={sigma_sample*1e3:.3f} mV, N_avg={n_eff} -> {sigma_scaled*1e3:.3f} mV)"
  )
  return sigma_scaled, desc


# =============================================================================
# 4. METRICHE TEMPORALI E MISURA IMPULSO IN INGRESSO
# =============================================================================
def _measure_risetime_10_90(
    t: np.ndarray, v: np.ndarray, v_base: float, v_peak: float, t_peak: float
) -> float:
  """Tempo di salita 10%-90% tra baseline e picco."""
  dv = v_peak - v_base
  if dv <= 0.0:
    return float("nan")
  mask = t <= t_peak
  t_m = t[mask]
  v_m = v[mask]
  if len(t_m) < 4:
    return float("nan")

  v10 = v_base + 0.10 * dv
  v90 = v_base + 0.90 * dv
  idx10 = np.flatnonzero((v_m[:-1] <= v10) & (v_m[1:] > v10))
  idx90 = np.flatnonzero((v_m[:-1] <= v90) & (v_m[1:] > v90))
  if len(idx10) == 0 or len(idx90) == 0:
    return float("nan")

  i10 = int(idx10[-1])
  i90 = int(idx90[0])
  t10 = t_m[i10] + (v10 - v_m[i10]) / max(v_m[i10 + 1] - v_m[i10], 1e-15) * (
      t_m[i10 + 1] - t_m[i10]
  )
  t90 = t_m[i90] + (v90 - v_m[i90]) / max(v_m[i90 + 1] - v_m[i90], 1e-15) * (
      t_m[i90 + 1] - t_m[i90]
  )
  return float(t90 - t10)


def _measure_fwhm(
    t: np.ndarray, v: np.ndarray, v_base: float, v_peak: float
) -> float:
  """Larghezza a meta altezza (FWHM) dell'impulso."""
  half_level = v_base + 0.50 * (v_peak - v_base)
  above = np.flatnonzero(v >= half_level)
  if len(above) < 2:
    return float("nan")
  return float(t[int(above[-1])] - t[int(above[0])])


def _measure_vin_pulse(
    t: np.ndarray,
    v_in: np.ndarray | None,
    pre_stop_s: float,
    gain_rel_err_vin: float,
    vscale_vin: float = float("nan"),
) -> dict[str, float]:
  """Estrae ampiezza impulso dV_in con propagazione analitica statistica + sistematica."""
  nan_res = {
      "dv_in_mv": float("nan"),
      "err_dv_in_stat_mv": float("nan"),
      "err_dv_in_sys_mv": float("nan"),
      "err_dv_in_tot_mv": float("nan"),
  }
  if v_in is None or not np.any(np.isfinite(v_in)):
    return nan_res

  valid = np.isfinite(t) & np.isfinite(v_in)
  t = t[valid]
  v_in = v_in[valid]

  pre_mask = t < pre_stop_s
  if np.sum(pre_mask) < 10:
    return nan_res

  v_base_in = float(np.mean(v_in[pre_mask]))
  std_base_in = float(np.std(v_in[pre_mask], ddof=1))
  err_base_in = std_base_in / np.sqrt(np.sum(pre_mask))

  v_min_raw = float(np.min(v_in))
  dv_raw = v_min_raw - v_base_in
  if abs(dv_raw) < 1e-6:
    return nan_res

  plat_mask = v_in <= (v_base_in + 0.80 * dv_raw)
  if np.sum(plat_mask) >= 5:
    v_plat = float(np.mean(v_in[plat_mask]))
    err_plat = float(np.std(v_in[plat_mask], ddof=1)) / np.sqrt(np.sum(plat_mask))
  else:
    v_plat = v_min_raw
    err_plat = std_base_in

  dv_in = v_plat - v_base_in
  err_stat = float(np.hypot(err_plat, err_base_in))

  err_sys_gain = gain_rel_err_vin * abs(dv_in)
  err_sys_scale = (0.01 * vscale_vin / np.sqrt(12.0)) if np.isfinite(vscale_vin) else 0.0
  err_sys = float(np.hypot(err_sys_gain, err_sys_scale))
  err_tot = float(np.hypot(err_stat, err_sys))

  return {
      "dv_in_mv": dv_in * 1e3,
      "err_dv_in_stat_mv": err_stat * 1e3,
      "err_dv_in_sys_mv": err_sys * 1e3,
      "err_dv_in_tot_mv": err_tot * 1e3,
  }


# =============================================================================
# 5. ANALISI SHAPER COMPENSATO: FIT LINEARE BASELINE + FIT PICCO + PROPAGAZIONE
# =============================================================================
def analyze_shaper_window(
    t: np.ndarray,
    v_out: np.ndarray,
    label: str,
    win_start_s: float,
    win_stop_s: float,
    peak_model: str = "cubic",
    peak_fit_frac: float = 0.85,
    sigma_override: float | None = None,
    sigma_source: str = "residui fit lineare baseline",
    gain_rel_err_vout: float = 0.03,
    vscale_vout: float = float("nan"),
    prefer_iminuit: bool = True,
) -> dict[str, object]:
  """Esegue fit lineare su baseline e fit sul picco tramite minimizzazione del chi^2."""
  valid = np.isfinite(t) & np.isfinite(v_out)
  t = t[valid]
  v_out = v_out[valid]

  # 1. Selezione regione baseline pre-impulso
  pre_stop = win_start_s - 2.0e-6
  pre_mask = t < pre_stop
  if np.sum(pre_mask) < 10:
    n_pre = max(15, int(0.08 * len(t)))
    pre_mask = np.zeros_like(t, dtype=bool)
    pre_mask[:n_pre] = True

  t_pre = t[pre_mask]
  v_pre = v_out[pre_mask]
  t_ref_base = float(np.mean(t_pre))
  dt_pre_us = (t_pre - t_ref_base) * 1.0e6  # tempo in us per condizionamento

  # Stima preliminare del rumore intorno al trend lineare della baseline
  p_init = np.polyfit(dt_pre_us, v_pre, 1)
  res_pre_init = v_pre - np.polyval(p_init, dt_pre_us)
  sigma_base_res = float(np.std(res_pre_init, ddof=2))

  if sigma_override is not None and np.isfinite(sigma_override) and sigma_override > 0.0:
    sigma_v = float(sigma_override)
    sigma_desc = sigma_source
  elif np.isfinite(sigma_base_res) and sigma_base_res > 1e-5:
    sigma_v = float(sigma_base_res)
    sigma_desc = "residui fit lineare baseline"
  else:
    sigma_v = 1e-4
    sigma_desc = "fallback minimo (0.100 mV)"

  # 2. Minimizzazione chi^2 per fit lineare sulla baseline: V(dt_us) = b0 + b1_us * dt_us
  fit_base = minimize_chi2(
      model_fn=_linear_model,
      x_data=dt_pre_us,
      y_data=v_pre,
      sigma_y=sigma_v,
      p0=[float(np.mean(v_pre)), 0.0],
      param_names=["b0", "b1_us"],
      prefer_iminuit=prefer_iminuit,
  )
  b0, b1_us = [float(x) for x in fit_base["popt"]]
  pcov_base = np.asarray(fit_base["pcov"], dtype=float)
  err_b0, err_b1_us = [float(x) for x in fit_base["perr"]]

  # 3. Finestra attiva attorno al picco
  win_mask = (t >= win_start_s) & (t <= win_stop_s)
  t_w = t[win_mask]
  v_w = v_out[win_mask]

  idx_max_raw = int(np.argmax(v_w))
  t_max_raw = float(t_w[idx_max_raw])
  v_max_raw = float(v_w[idx_max_raw])
  v_base_at_raw = b0 + b1_us * ((t_max_raw - t_ref_base) * 1.0e6)
  dv_raw = v_max_raw - v_base_at_raw

  # Componente connessa sopra peak_fit_frac * dv_raw attorno al massimo
  thresh = v_base_at_raw + peak_fit_frac * dv_raw
  above_thresh = v_w >= thresh
  left = idx_max_raw
  while left > 0 and above_thresh[left - 1]:
    left -= 1
  right = idx_max_raw
  while right < len(v_w) - 1 and above_thresh[right + 1]:
    right += 1

  if (right - left + 1) < 9:
    left = max(0, idx_max_raw - 4)
    right = min(len(v_w) - 1, idx_max_raw + 4)

  t_pk_fit = t_w[left : right + 1]
  v_pk_fit = v_w[left : right + 1]

  # Asse normalizzato adimensionale s in [-1, 1] per stabilita numerica assoluta
  t_mid = 0.5 * float(t_pk_fit[0] + t_pk_fit[-1])
  t_half = max(0.5 * float(t_pk_fit[-1] - t_pk_fit[0]), 1e-9)
  s_pk = (t_pk_fit - t_mid) / t_half
  s_raw = (t_max_raw - t_mid) / t_half

  model_name = peak_model.strip().lower()
  if model_name in ("cubic", "cubica", "poly3"):
    p0_cub = [v_max_raw, 0.0, -max(dv_raw * (1.0 - peak_fit_frac), 1e-4), 0.0]
    fit_pk = minimize_chi2(
        model_fn=_cubic_model,
        x_data=s_pk,
        y_data=v_pk_fit,
        sigma_y=sigma_v,
        p0=p0_cub,
        param_names=["c0", "c1", "c2", "c3"],
        prefer_iminuit=prefer_iminuit,
    )
    c0, c1, c2, c3 = [float(x) for x in fit_pk["popt"]]
    pcov_pk = np.asarray(fit_pk["pcov"], dtype=float)

    # Radici di V'(s) = 3*c3*s^2 + 2*c2*s + c1 = 0 con V''(s) < 0
    roots = np.roots([3.0 * c3, 2.0 * c2, c1])
    real_roots = [float(r.real) for r in roots if abs(r.imag) < 1e-9]
    valid_maxima = [
        r for r in real_roots
        if (-1.2 <= r <= 1.2) and ((2.0 * c2 + 6.0 * c3 * r) < 0.0)
    ]
    if not valid_maxima:
      raise RuntimeError(
          f"Nessun massimo locale valido trovato dal fit cubico (radici={real_roots})."
      )

    s_star = min(valid_maxima, key=lambda r: abs(r - s_raw))
    v_second_s = 2.0 * c2 + 6.0 * c3 * s_star

    t_peak = t_mid + s_star * t_half
    v_peak = float(c0 + c1 * s_star + c2 * (s_star**2) + c3 * (s_star**3))

    # Propagazione analitica tramite funzione implicita su V'(s*) = 0
    grad_s = -(1.0 / v_second_s) * np.array(
        [0.0, 1.0, 2.0 * s_star, 3.0 * (s_star**2)], dtype=float
    )
    grad_v = np.array([1.0, s_star, s_star**2, s_star**3], dtype=float)
    err_t_peak = float(np.sqrt(max(float(grad_s @ pcov_pk @ grad_s), 0.0))) * t_half
    err_v_peak_stat = float(np.sqrt(max(float(grad_v @ pcov_pk @ grad_v), 0.0)))
    v_pk_model = _cubic_model(s_pk, c0, c1, c2, c3)

  elif model_name in ("parabola", "parabolico", "poly2"):
    drop_init = max(dv_raw * (1.0 - peak_fit_frac), 1e-4)
    fit_pk = minimize_chi2(
        model_fn=_parabola_model,
        x_data=s_pk,
        y_data=v_pk_fit,
        sigma_y=sigma_v,
        p0=[v_max_raw, 0.0, -drop_init],
        bounds=([-np.inf, -np.inf, -np.inf], [np.inf, np.inf, -1e-9]),
        param_names=["c0", "c1", "c2"],
        prefer_iminuit=prefer_iminuit,
    )
    c0, c1, c2 = [float(x) for x in fit_pk["popt"]]
    pcov_pk = np.asarray(fit_pk["pcov"], dtype=float)

    s_star = -c1 / (2.0 * c2)
    t_peak = t_mid + s_star * t_half
    v_peak = c0 - (c1**2) / (4.0 * c2)

    grad_s = np.array([0.0, -1.0 / (2.0 * c2), c1 / (2.0 * (c2**2))], dtype=float)
    grad_v = np.array([1.0, -c1 / (2.0 * c2), (c1**2) / (4.0 * (c2**2))], dtype=float)
    err_t_peak = float(np.sqrt(max(float(grad_s @ pcov_pk @ grad_s), 0.0))) * t_half
    err_v_peak_stat = float(np.sqrt(max(float(grad_v @ pcov_pk @ grad_v), 0.0)))
    v_pk_model = _parabola_model(s_pk, c0, c1, c2)

  elif model_name in ("lorentz", "lorentzian", "lorentziana"):
    fit_pk = minimize_chi2(
        model_fn=_lorentzian_model,
        x_data=s_pk,
        y_data=v_pk_fit,
        sigma_y=sigma_v,
        p0=[v_base_at_raw, dv_raw, s_raw, 2.0],
        bounds=([-5.0, 0.0, -1.5, 1e-3], [5.0, 10.0, 1.5, 50.0]),
        param_names=["y0", "amp", "s_peak", "gamma"],
        prefer_iminuit=prefer_iminuit,
    )
    y0_l, amp_l, s_star, gamma_l = [float(x) for x in fit_pk["popt"]]
    pcov_pk = np.asarray(fit_pk["pcov"], dtype=float)

    t_peak = t_mid + s_star * t_half
    v_peak = y0_l + amp_l
    err_t_peak = float(np.sqrt(max(float(pcov_pk[2, 2]), 0.0))) * t_half
    var_v_pk = pcov_pk[0, 0] + pcov_pk[1, 1] + 2.0 * pcov_pk[0, 1]
    err_v_peak_stat = float(np.sqrt(max(float(var_v_pk), 0.0)))
    v_pk_model = _lorentzian_model(s_pk, y0_l, amp_l, s_star, gamma_l)
  else:
    raise ValueError(
        f"peak_model non supportato: {peak_model!r} (usa 'cubic', 'parabola' o 'lorentzian')"
    )

  # 4. Estrapolazione analitica della baseline a t_peak e propagazione covarianza
  dt_eval_us = (t_peak - t_ref_base) * 1.0e6
  err_t_peak_us = err_t_peak * 1.0e6
  v_base_at_peak = b0 + b1_us * dt_eval_us
  var_v_base_stat = (
      pcov_base[0, 0]
      + (dt_eval_us**2) * pcov_base[1, 1]
      + 2.0 * dt_eval_us * pcov_base[0, 1]
      + (b1_us * err_t_peak_us) ** 2
  )
  err_v_base_stat = float(np.sqrt(max(float(var_v_base_stat), 0.0)))

  # 5. Ampiezza netta dV = V_peak - V_base(t_peak) + sistematico scala oscilloscopio
  dv_peak = v_peak - v_base_at_peak
  err_dv_stat = float(np.hypot(err_v_peak_stat, err_v_base_stat))

  err_sys_gain = gain_rel_err_vout * abs(dv_peak)
  err_sys_scale = (0.01 * vscale_vout / np.sqrt(12.0)) if np.isfinite(vscale_vout) else 0.0
  err_dv_sys = float(np.hypot(err_sys_gain, err_sys_scale))
  err_dv_tot = float(np.hypot(err_dv_stat, err_dv_sys))

  # 6. Metriche temporali e undershoot rispetto alla baseline lineare
  v_base_curve_w = b0 + b1_us * ((t_w - t_ref_base) * 1.0e6)
  undershoot_mv = float(max(0.0, np.max(v_base_curve_w - v_w) * 1e3))
  tr_10_90 = _measure_risetime_10_90(t_w, v_w, v_base_at_peak, v_peak, t_peak)
  fwhm = _measure_fwhm(t_w, v_w, v_base_at_peak, v_peak)

  return {
      "label": label,
      "optimizer": fit_pk["optimizer"],
      "peak_model": model_name,
      "sigma_v_mv": sigma_v * 1e3,
      "sigma_desc": sigma_desc,
      "b0_mv": b0 * 1e3,
      "err_b0_mv": err_b0 * 1e3,
      "b1_mv_per_us": b1_us * 1e3,
      "err_b1_mv_per_us": err_b1_us * 1e3,
      "chi2_base": fit_base["chi2_min"],
      "dof_base": fit_base["dof"],
      "chi2_red_base": fit_base["chi2_red"],
      "pval_base": fit_base["p_value"],
      "v_base_at_peak_mv": v_base_at_peak * 1e3,
      "err_v_base_stat_mv": err_v_base_stat * 1e3,
      "t_peak_us": t_peak * 1e6,
      "err_t_peak_ns": err_t_peak * 1e9,
      "v_peak_mv": v_peak * 1e3,
      "err_v_peak_stat_mv": err_v_peak_stat * 1e3,
      "chi2_peak": fit_pk["chi2_min"],
      "dof_peak": fit_pk["dof"],
      "chi2_red_peak": fit_pk["chi2_red"],
      "pval_peak": fit_pk["p_value"],
      "dv_peak_mv": dv_peak * 1e3,
      "err_dv_stat_mv": err_dv_stat * 1e3,
      "err_dv_sys_mv": err_dv_sys * 1e3,
      "err_dv_tot_mv": err_dv_tot * 1e3,
      "undershoot_mv": undershoot_mv,
      "tr_10_90_us": tr_10_90 * 1e6,
      "fwhm_us": fwhm * 1e6,
      "t_pre": t_pre,
      "v_pre_fit": _linear_model(dt_pre_us, b0, b1_us),
      "t_pk_fit": t_pk_fit,
      "v_pk_fit": v_pk_fit,
      "v_pk_model": v_pk_model,
      "t_w": t_w,
      "v_w": v_w,
  }


# =============================================================================
# 6. ESECUZIONE PRINCIPALE E GRAFICI
# =============================================================================
def main() -> None:
  script_dir = Path(__file__).resolve().parent
  sim_root = DEFAULT_BASE_DIR / "ANALISI_DATI/SIMULAZIONI"
  out_img_dir = DEFAULT_BASE_DIR / "PRESENTAZIONE/IMMAGINI"
  out_img_dir.mkdir(parents=True, exist_ok=True)

  sync_csv = (
      sim_root
      / "sim_shaper_compensato/waveforms_synced/impulso_T5us_sync.csv"
  )
  if not sync_csv.exists():
    raise FileNotFoundError(
        f"File sincronizzato non trovato: {sync_csv}\n"
        "Esegui prima sync_shaper_compensato.py per generarlo."
    )

  # --- Parametri configurabili ---
  win_start_s = -5.0e-6
  win_stop_s = 70.0e-6
  peak_model = "cubic"       # "cubic" (consigliato), "parabola" oppure "lorentzian"
  peak_fit_frac = 0.9      # fitta la regione connessa sopra l'85% del picco
  n_avg_exp = 16             # 16 se la traccia segnale e mediata su 16, 1 se SAMPLE
  use_mad_noise = False      # True per stima robusta MAD dal rumore AC, False per std
  prefer_iminuit = True      # usa iminuit se installato, altrimenti least_squares esatto

  # Incertezza sistematica relativa di guadagno verticale Tektronix TBS1102B (3%)
  gain_rel_err_vin = 0.032
  gain_rel_err_vout = 0.032

  noise_csv = _resolve_noise_csv(script_dir, NOISE_DIR_DEFAULT)
  exp_meta = _resolve_file([
      DEFAULT_BASE_DIR
      / "MISURE_UTILI_CATENA/shaper_compensato_Rpz_T5us_200Hz_medie/metadata.json",
  ])
  scales = _load_scope_scales(exp_meta)

  sigma_exp_from_noise, noise_desc = _estimate_noise_sigma(
      noise_csv=noise_csv,
      n_avg=n_avg_exp,
      use_mad=use_mad_noise,
  )

  comp = get_component_params("shaper_compensato")
  rpz_val = comp.get("Rpz", comp.get("R_pz", None))

  df = pd.read_csv(sync_csv)
  t_s = df["time_s"].to_numpy(dtype=float)

  traces: list[dict[str, object]] = []
  vin_info_exp: dict[str, float] | None = None
  vin_info_sim: dict[str, float] | None = None

  if "CH2_exp_V" in df.columns:
    traces.append(
        analyze_shaper_window(
            t=t_s,
            v_out=df["CH2_exp_V"].to_numpy(dtype=float),
            label="Sperimentale (CH2)",
            win_start_s=win_start_s,
            win_stop_s=win_stop_s,
            peak_model=peak_model,
            peak_fit_frac=peak_fit_frac,
            sigma_override=sigma_exp_from_noise,
            sigma_source=noise_desc,
            gain_rel_err_vout=gain_rel_err_vout,
            vscale_vout=scales["CH2"],
            prefer_iminuit=prefer_iminuit,
        )
    )
    if "CH1_exp_V" in df.columns:
      vin_info_exp = _measure_vin_pulse(
          t=t_s,
          v_in=df["CH1_exp_V"].to_numpy(dtype=float),
          pre_stop_s=win_start_s - 2.0e-6,
          gain_rel_err_vin=gain_rel_err_vin,
          vscale_vin=scales["CH1"],
      )

  if "CH2_sim_V" in df.columns:
    traces.append(
        analyze_shaper_window(
            t=t_s,
            v_out=df["CH2_sim_V"].to_numpy(dtype=float),
            label="Simulazione LTspice",
            win_start_s=win_start_s,
            win_stop_s=win_stop_s,
            peak_model=peak_model,
            peak_fit_frac=peak_fit_frac,
            sigma_override=None,
            sigma_source="fallback minimo (sim)",
            gain_rel_err_vout=0.0,
            prefer_iminuit=prefer_iminuit,
        )
    )
    if "CH1_sim_V" in df.columns:
      vin_info_sim = _measure_vin_pulse(
          t=t_s,
          v_in=df["CH1_sim_V"].to_numpy(dtype=float),
          pre_stop_s=win_start_s - 2.0e-6,
          gain_rel_err_vin=0.0,
      )

  print("\n" + "=" * 84)
  print(f"ANALISI SHAPER COMPENSATO - MINIMIZZAZIONE CHI^2 ({peak_model.upper()})")
  print(f"Finestra attiva    : [{win_start_s*1e6:.1f}, {win_stop_s*1e6:.1f}] us | Soglia picco >= {peak_fit_frac*100:.0f}%")
  if rpz_val is not None:
    print(f"Parametro Rpz      : {rpz_val}")
  print(f"Scale oscilloscopio: CH1={scales['CH1']} V/div, CH2={scales['CH2']} V/div")
  print(f"Errore AC (CH2)    : {noise_desc}")
  print("-" * 84)

  for idx, tr in enumerate(traces):
    print(f"[{tr['label']}] - Minimizzatore: {tr['optimizer']}")
    print(
        f"  Sigma fit (CH2)    : {tr['sigma_v_mv']:.4f} mV ({tr['sigma_desc']})"
    )
    print(
        f"  Fit lin. baseline  : b0 = {tr['b0_mv']:+.3f} +/- {tr['err_b0_mv']:.3f} mV | "
        f"b1 = {tr['b1_mv_per_us']:+.4f} +/- {tr['err_b1_mv_per_us']:.4f} mV/us "
        f"[chi2_rid={tr['chi2_red_base']:.2f}, dof={tr['dof_base']}, p={tr['pval_base']:.3f}]"
    )
    print(
        f"  V_base @ t_peak    : {tr['v_base_at_peak_mv']:+.3f} +/- {tr['err_v_base_stat_mv']:.3f} mV (stat)"
    )
    print(
        f"  Posizione picco    : t_peak = {tr['t_peak_us']:.4f} +/- {tr['err_t_peak_ns']/1e3:.4f} us "
        f"(+/- {tr['err_t_peak_ns']:.1f} ns) "
        f"[chi2_rid={tr['chi2_red_peak']:.2f}, dof={tr['dof_peak']}, p={tr['pval_peak']:.3f}]"
    )
    print(
        f"  Quota assoluta Vpk : V_peak = {tr['v_peak_mv']:.3f} +/- {tr['err_v_peak_stat_mv']:.3f} mV (stat)"
    )
    print(
        f"  Ampiezza netta dV  : {tr['dv_peak_mv']:.3f} +/- {tr['err_dv_stat_mv']:.3f} (stat) "
        f"+/- {tr['err_dv_sys_mv']:.3f} (sys) -> +/- {tr['err_dv_tot_mv']:.3f} mV (tot)"
    )
    print(
        f"  Salita 10%-90%     : {tr['tr_10_90_us']:.2f} us | FWHM = {tr['fwhm_us']:.2f} us | "
        f"Undershoot = {tr['undershoot_mv']:.2f} mV"
    )

    vin_info = vin_info_exp if idx == 0 and "CH2_exp_V" in df.columns else vin_info_sim
    if vin_info is not None and np.isfinite(vin_info["dv_in_mv"]):
      dv_in_abs = abs(vin_info["dv_in_mv"])
      dv_out_val = float(tr["dv_peak_mv"])
      gain_ratio = dv_out_val / dv_in_abs
      rel_stat_g = np.hypot(
          float(tr["err_dv_stat_mv"]) / dv_out_val,
          vin_info["err_dv_in_stat_mv"] / dv_in_abs,
      )
      rel_sys_g = np.hypot(
          float(tr["err_dv_sys_mv"]) / dv_out_val,
          vin_info["err_dv_in_sys_mv"] / dv_in_abs,
      )
      err_g_stat = gain_ratio * rel_stat_g
      err_g_sys = gain_ratio * rel_sys_g
      err_g_tot = float(np.hypot(err_g_stat, err_g_sys))
      print(
          f"  Impulso ingresso   : dV_in = {vin_info['dv_in_mv']:.2f} +/- {vin_info['err_dv_in_stat_mv']:.2f} (stat) "
          f"+/- {vin_info['err_dv_in_sys_mv']:.2f} (sys) mV"
      )
      print(
          f"  Guadagno |dVout/dVin|: {gain_ratio:.5f} +/- {err_g_stat:.5f} (stat) "
          f"+/- {err_g_sys:.5f} (sys) -> +/- {err_g_tot:.5f} (tot)"
      )
    print("-" * 84)
  print("=" * 84)

  # --- Grafico completo (Segnale + Fit Baseline + Fit Picco + Residui Picco) ---
  fig = plt.figure(figsize=(9.5, 6.4))
  gs = fig.add_gridspec(2, 1, height_ratios=[2.5, 1.0], hspace=0.14)
  ax_main = fig.add_subplot(gs[0])
  ax_res = fig.add_subplot(gs[1])

  if "CH2_sim_V" in df.columns:
    m_sim = (t_s >= float(traces[0]["t_pre"][0])) & (t_s <= win_stop_s)
    ax_main.plot(
        t_s[m_sim] * 1e6,
        df["CH2_sim_V"].to_numpy(dtype=float)[m_sim] * 1e3,
        "-",
        lw=1.8,
        color="#1f77b4",
        label=r"Sim $V_{\mathrm{out}}$",
    )
  if "CH2_exp_V" in df.columns:
    m_exp = (t_s >= float(traces[0]["t_pre"][0])) & (t_s <= win_stop_s)
    ax_main.plot(
        t_s[m_exp] * 1e6,
        df["CH2_exp_V"].to_numpy(dtype=float)[m_exp] * 1e3,
        ".",
        ms=2.3,
        alpha=0.65,
        color="#2ca02c",
        label=r"Exp $V_{\mathrm{out}}$",
    )

  for tr in traces:
    lbl = str(tr["label"])
    is_exp = "Sperimentale" in lbl
    col_pk = "#d62728" if is_exp else "#ff7f0e"
    col_base = "#8c564b" if is_exp else "#17becf"

    t_pre_us = np.asarray(tr["t_pre"], dtype=float) * 1e6
    v_pre_m_mv = np.asarray(tr["v_pre_fit"], dtype=float) * 1e3
    ax_main.plot(
        t_pre_us,
        v_pre_m_mv,
        "--",
        lw=1.6,
        color=col_base,
        label=f"Baseline lin. {lbl}",
    )

    t_pk_us = np.asarray(tr["t_pk_fit"], dtype=float) * 1e6
    v_pk_m_mv = np.asarray(tr["v_pk_model"], dtype=float) * 1e3
    v_pk_d_mv = np.asarray(tr["v_pk_fit"], dtype=float) * 1e3
    ax_main.plot(
        t_pk_us,
        v_pk_m_mv,
        "-",
        lw=2.2,
        color=col_pk,
        label=f"Fit picco ({tr['peak_model']}) {lbl}: $t_p={tr['t_peak_us']:.2f}\,\mu$s",
    )
    ax_main.plot([tr["t_peak_us"]], [tr["v_peak_mv"]], "o", ms=5.5, color=col_pk)

    res_pk_mv = v_pk_d_mv - v_pk_m_mv
    ax_res.plot(
        t_pk_us,
        res_pk_mv,
        ".",
        ms=3.0,
        alpha=0.8,
        color=col_pk,
        label=f"Residui picco {lbl} ($\chi^2_{{\mathrm{{rid}}}}={tr['chi2_red_peak']:.2f}$)",
    )

  ax_main.set_ylabel(r"$V_{\mathrm{out}}$ [mV]")
  ax_main.grid(True, alpha=0.3)
  ax_main.legend(loc="upper right", fontsize=8.0, ncol=2)

  ax_res.axhline(0.0, color="#111111", lw=1.0, ls="--")
  ax_res.set_xlabel(r"Tempo $t$ [$\mu$s]")
  ax_res.set_ylabel(r"Residui picco [mV]")
  ax_res.grid(True, alpha=0.3)
  ax_res.legend(loc="upper right", fontsize=8.0)

  out_pdf = out_img_dir / f"shaper_comp_fit_chi2_{peak_model}.pdf"
  fig.savefig(out_pdf, bbox_inches="tight")
  print(f"[OK] Grafico salvato in: {out_pdf}")
  plt.show()


if __name__ == "__main__":
  main()
