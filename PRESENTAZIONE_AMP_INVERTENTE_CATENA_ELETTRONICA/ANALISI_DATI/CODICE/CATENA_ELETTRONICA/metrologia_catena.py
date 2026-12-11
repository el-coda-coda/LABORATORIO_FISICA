from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist

from waveform_sync_plot import DEFAULT_BASE_DIR

try:
  from iminuit import Minuit
  HAS_IMINUIT = True
except ImportError:
  HAS_IMINUIT = False

# Cartella predefinita del rumore della catena (uscita su Canale 2)
NOISE_DIR_DEFAULT = (
    DEFAULT_BASE_DIR
    / "MISURE_UTILI_CATENA/stadio_finale_biased_rumore_catena_sample"
)

DEFAULT_DIR = Path("/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA")
DEFAULT_NOISE_DIR = DEFAULT_DIR / "MISURE_UTILI_CATENA/stadio_finale_biased_rumore_catena_sample"

def get_num_avg(metadata_dir: Path, fallback: int = 1) -> int:
  """Restituisce il numero di medie (num_avg) dal file metadata.json.

  Se acquire.mode non e' 'AVERAGE', restituisce 1; se il file o il campo
  mancano/non sono validi, restituisce `fallback`.
  """
  
  path = metadata_dir / "metadata.json"
  if path.is_dir():
    exact = path / "metadata.json"
    if exact.exists():
      path = exact
    else:
      matches = sorted(path.glob("metadata*.json"))
      if not matches:
        return int(fallback)
      path = matches[0]

  if not path.exists():
    return int(fallback)

  with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

  acquire = data.get("acquire", {})
  if not isinstance(acquire, dict):
    return int(fallback)

  mode = str(acquire.get("mode", "")).strip().upper()
  raw_avg = acquire.get("num_avg", fallback)
  if raw_avg is None:
    return int(fallback)

  n_avg = int(raw_avg)
  if mode and mode != "AVERAGE":
    return 1
  return max(1, n_avg)

def carica_scale_oscilloscopio(metadata_dir: Path | str) -> dict[str, float]:
  """Legge vertical_scale (V/div) di CH1 e CH2 da metadata.json se presente."""
  scales = {"CH1": float("nan"), "CH2": float("nan")}
  path = Path(metadata_dir)
  meta_json = path / "metadata.json" if path.is_dir() else path
  if not meta_json.exists():
    return scales

  try:
    data = json.loads(meta_json.read_text(encoding="utf-8"))
    traces = data.get("traces", {})
    if not isinstance(traces, dict):
      return scales

    for ch in ("CH1", "CH2"):
      tr = traces.get(ch)
      if isinstance(tr, dict) and tr.get("vertical_scale") is not None:
        scales[ch] = float(tr["vertical_scale"])

    # Fallback se in traces è presente un solo canale (es. solo CH2)
    present = {
        k: float(v["vertical_scale"])
        for k, v in traces.items()
        if isinstance(v, dict) and v.get("vertical_scale") is not None
    }
    if len(present) == 1:
      only_val = next(iter(present.values()))
      for ch in ("CH1", "CH2"):
        if ch not in present:
          scales[ch] = only_val
  except Exception:
    pass
  return scales


def _leggi_serie_canale(csv_path: Path, channel: str = "CH2") -> np.ndarray:
  """Estrae i campioni numerici di CH1 o CH2 da waveforms.csv o F00xxCH*.CSV."""
  ch_up = channel.strip().upper()
  if csv_path.name.upper().endswith(f"{ch_up}.CSV"):
    df_raw = pd.read_csv(csv_path, header=None)
    return pd.to_numeric(df_raw.iloc[:, 4], errors="coerce").dropna().to_numpy(dtype=float)

  df_n = pd.read_csv(csv_path)
  candidates = (
      (f"{ch_up}_V", ch_up, f"{ch_up.lower()}_v", ch_up.lower(), "V_out")
      if ch_up == "CH2"
      else (f"{ch_up}_V", ch_up, f"{ch_up.lower()}_v", ch_up.lower(), "V_in")
  )
  for col in candidates:
    if col in df_n.columns:
      return pd.to_numeric(df_n[col], errors="coerce").dropna().to_numpy(dtype=float)

  num_cols = list(df_n.select_dtypes(include=[np.number]).columns)
  idx_fallback = 1 if ch_up == "CH2" and len(num_cols) >= 2 else 0
  if len(num_cols) > idx_fallback:
    return pd.to_numeric(df_n[num_cols[idx_fallback]], errors="coerce").dropna().to_numpy(dtype=float)
  return np.array([], dtype=float)


def risolvi_file_rumore(
    script_dir: Path | None = None,
    noise_dir: Path = NOISE_DIR_DEFAULT,
    channel: str = "CH2",
) -> Path | None:
  """Individua il CSV di rumore nella cartella dedicata o nei percorsi di fallback."""
  ch_up = channel.strip().upper()
  candidates: list[Path] = []
  if noise_dir.exists():
    candidates.append(noise_dir / "waveforms.csv")
    candidates.extend(sorted(noise_dir.glob(f"*{ch_up}.CSV")))
    candidates.extend(sorted(noise_dir.glob(f"*{ch_up.lower()}*.csv")))

  candidates.append(DEFAULT_BASE_DIR / "MISURE_UTILI_CATENA/rumore_catena/waveforms.csv")
  if script_dir is not None:
    candidates.append(script_dir / "waveforms.csv")
  candidates.append(Path("waveforms.csv"))

  for cand in candidates:
    if cand.exists() and cand.is_file():
      return cand
  return None


def stima_rumore_ch2(
    noise_csv: Path | None = None,
    script_dir: Path | None = None,
    noise_dir: Path = NOISE_DIR_DEFAULT,
    channel: str = "CH2",
    n_avg: int = 1,
    use_mad: bool = False,
) -> tuple[float | None, str]:
  """Stima l'incertezza statistica verticale sigma_V su CH2, scalata per sqrt(n_avg).

  Restituisce `(sigma_V_in_Volt, descrizione_testuale)`.
  """
  target_csv = noise_csv or risolvi_file_rumore(
      script_dir=script_dir, noise_dir=noise_dir, channel=channel
  )
  if target_csv is None or not target_csv.exists():
    return None, "file rumore AC non trovato"

  vals = _leggi_serie_canale(target_csv, channel=channel)
  if len(vals) < 10:
    return None, f"pochi campioni validi su {channel} in {target_csv.name}"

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
      f"{target_csv.parent.name}/{target_csv.name} [{channel.upper()}] "
      f"({metric_name}_sample={sigma_sample*1e3:.3f} mV, N_avg={n_eff} -> {sigma_scaled*1e3:.3f} mV)"
  )
  return sigma_scaled, desc


def propaga_errore_scala(
    dv: float,
    err_stat: float,
    gain_rel_err: float = 0.032,
    vscale: float = float("nan"),
    scale_res_div: float = 0.0,
    rectangular_gain: bool = True,
) -> tuple[float, float]:
  """Combina errore casuale e sistematico di scala secondo convenzione GUM.

  Parametri
  ---------
  dv : float
      Escursione di tensione misurata [V].
  err_stat : float
      Incertezza casuale/di lettura già stimata [V] (es. da rumore pre-trigger
      o discretizzazione 0.1 * V/div / sqrt(12)), non modificata dal guadagno.
  gain_rel_err : float
      Tolleranza relativa massima +/-a sul guadagno verticale (default 0.032).
  vscale : float
      Portata verticale CH [V/div] letta da metadata.json (NaN se assente).
  scale_res_div : float
      Eventuale risoluzione sistematica residua in frazioni di divisione
      (default 0.0 se la discretizzazione è già inclusa in err_stat).
  rectangular_gain : bool
      Se True (default), tratta +/-gain_rel_err come distribuzione rettangolare
      e divide per sqrt(3), coerentemente con fit_lineare_catena_completa_analisi.py.

  Ritorna
  -------
  (err_sys, err_tot) : tuple[float, float]
      Incertezza sistematica e incertezza totale combinata in quadratura [V].
  """
  gain_factor = (1.0 / np.sqrt(3.0)) if rectangular_gain else 1.0
  err_sys_gain = float(gain_rel_err) * gain_factor * abs(float(dv))

  if np.isfinite(vscale) and scale_res_div > 0.0:
    err_sys_scale = (float(scale_res_div) * float(vscale)) / np.sqrt(12.0)
  else:
    err_sys_scale = 0.0

  err_sys = float(np.hypot(err_sys_gain, err_sys_scale))
  err_tot = float(np.hypot(float(err_stat), err_sys))
  return err_sys, err_tot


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
  """Minimizza esplicitamente chi^2(theta) = sum(((y - f(x; theta)) / sigma_y)^2)."""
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
    m.errordef = Minuit.LEAST_SQUARES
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
  
def stima_baseline_e_rumore_pretrigger(
    csv_path: Path,
    channel: str = "CH2",
    t_max_pretrigger: float | None = None,
    pretrigger_fraction: float = 0.08,
    n_avg: int = 1,
    use_mad: bool = False,
) -> tuple[float, float, str]:
  """Stima media (baseline) e deviazione standard (rumore) nella regione pre-trigger.

  Restituisce `(baseline_V, sigma_V_scaled, descrizione)`.
  """
  df = pd.read_csv(csv_path)
  t_col = next(
      (c for c in ("time_s", "TIME", "time", "t_s", "t") if c in df.columns),
      df.columns[0],
  )
  t = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=float)

  ch_up = channel.strip().upper()
  candidates = (
      (f"{ch_up}_V", ch_up, f"{ch_up.lower()}_v", ch_up.lower(), "V_out")
      if ch_up == "CH2"
      else (f"{ch_up}_V", ch_up, f"{ch_up.lower()}_v", ch_up.lower(), "V_in")
  )
  v_col = next((c for c in candidates if c in df.columns), None)
  if v_col is None:
    num_cols = list(df.select_dtypes(include=[np.number]).columns)
    v_col = num_cols[1] if ch_up == "CH2" and len(num_cols) >= 2 else num_cols[0]

  v = pd.to_numeric(df[v_col], errors="coerce").to_numpy(dtype=float)
  valid = np.isfinite(t) & np.isfinite(v)
  t, v = t[valid], v[valid]

  if t_max_pretrigger is None:
    t_cutoff = float(t[0] + pretrigger_fraction * (t[-1] - t[0]))
  else:
    t_cutoff = float(t_max_pretrigger)

  v_base = v[t <= t_cutoff]
  if len(v_base) < 10:
    raise ValueError(f"Pochi campioni pre-trigger ({len(v_base)}) prima di t={t_cutoff:g} s.")

  baseline = float(np.median(v_base) if use_mad else np.mean(v_base))
  if use_mad:
    sigma_sample = float(1.4826 * np.median(np.abs(v_base - baseline)))
  else:
    sigma_sample = float(np.std(v_base, ddof=1))

  n_eff = max(int(n_avg), 1)
  sigma_scaled = sigma_sample / np.sqrt(n_eff)
  desc = (
      f"{csv_path.name} [{ch_up}] pre-trigger <= {t_cutoff*1e6:.2f} us "
      f"(N={len(v_base)}): baseline={baseline*1e3:.3f} mV, "
      f"sigma={sigma_scaled*1e3:.3f} mV"
  )
  return baseline, sigma_scaled, desc

def sigma_lsb_from_scale(scale):
    lsb = 8/256 * scale
    sigma_lsb = lsb / np.sqrt(3.0)
    print(f"LSB = {lsb}")
    return sigma_lsb

def get_voltage_digit_errors(dir_waveform: Path, dir_noise: Path = DEFAULT_NOISE_DIR, n_avg: float = 16.0, ch: str = "CH2"):
    path_metadata = dir_waveform / "metadata.json"
    path_noise = dir_noise / "waveforms.csv"
    
    sigma_scaled, _ = stima_rumore_ch2(path_noise)
    sigma_noise = sigma_scaled/np.sqrt(n_avg)
    scala = carica_scale_oscilloscopio(path_metadata)
    sigma_lsb_ch = sigma_lsb_from_scale(scala[ch])
    sigma_tot_ch = np.sqrt((sigma_noise)**2 + sigma_lsb_ch**2)
    
    print(f"Errors: sigma LSB {sigma_lsb_ch:.3e}, NOISE {sigma_noise:.3e}, TOT {sigma_tot_ch:.3e}")
    
    return sigma_tot_ch

def get_time_digit_errors(dir_metadata: Path, channel: str = "CH1") -> tuple[float, float]:
    with open(dir_metadata / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    xincr = float(meta["traces"][channel]["xincr"])

    return xincr, xincr / np.sqrt(12)