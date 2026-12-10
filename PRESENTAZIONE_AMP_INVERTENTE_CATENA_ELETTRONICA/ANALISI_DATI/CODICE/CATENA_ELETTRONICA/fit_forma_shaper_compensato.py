from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from LabPhysicsTools import plot_typo
from componenti_catena import get_component_params
from metrologia_catena import (
    carica_scale_oscilloscopio,
    minimize_chi2,
    propaga_errore_scala,
)
from waveform_sync_plot import DEFAULT_BASE_DIR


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
  err_sys, err_tot = propaga_errore_scala(
      dv=dv_in,
      err_stat=err_stat,
      gain_rel_err=gain_rel_err_vin,
      vscale=vscale_vin,
      scale_res_div=0.0,
      rectangular_gain=True,
  )

  return {
      "dv_in_mv": dv_in * 1e3,
      "err_dv_in_stat_mv": err_stat * 1e3,
      "err_dv_in_sys_mv": err_sys * 1e3,
      "err_dv_in_tot_mv": err_tot * 1e3,
  }


def analyze_shaper_window(
    t: np.ndarray,
    v_out: np.ndarray,
    label: str,
    win_start_s: float,
    win_stop_s: float,
    peak_model: str = "cubic",
    peak_fit_frac: float = 0.90,
    sigma_override: float | None = None,
    sigma_source: str = "residui fit lineare baseline",
    gain_rel_err_vout: float = 0.032,
    vscale_vout: float = float("nan"),
    prefer_iminuit: bool = True,
) -> dict[str, object]:
  """Esegue fit lineare su baseline e fit sul picco tramite minimizzazione del chi^2."""
  valid = np.isfinite(t) & np.isfinite(v_out)
  t = t[valid]
  v_out = v_out[valid]

  # 1. Selezione regione baseline pre-impulso e stima rumore casuale dai residui
  pre_stop = win_start_s - 2.0e-6
  pre_mask = t < pre_stop
  if np.sum(pre_mask) < 10:
    n_pre = max(15, int(0.08 * len(t)))
    pre_mask = np.zeros_like(t, dtype=bool)
    pre_mask[:n_pre] = True

  t_pre = t[pre_mask]
  v_pre = v_out[pre_mask]
  t_ref_base = float(np.mean(t_pre))
  dt_pre_us = (t_pre - t_ref_base) * 1.0e6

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

  # 2. Minimizzazione chi^2 per fit lineare sulla baseline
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

  # 4. Estrapolazione baseline a t_peak e propagazione covarianza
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

  # 5. Ampiezza netta dV + propagazione errore sistematico di scala (GUM rettangolare)
  dv_peak = v_peak - v_base_at_peak
  err_dv_stat = float(np.hypot(err_v_peak_stat, err_v_base_stat))
  err_dv_sys, err_dv_tot = propaga_errore_scala(
      dv=dv_peak,
      err_stat=err_dv_stat,
      gain_rel_err=gain_rel_err_vout,
      vscale=vscale_vout,
      scale_res_div=0.0,
      rectangular_gain=True,
  )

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


def main() -> None:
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

  print(f"File waveform shaper comp.   : {sync_csv}")

  win_start_s = -5.0e-6
  win_stop_s = 70.0e-6
  peak_model = "cubic"
  peak_fit_frac = 0.90
  prefer_iminuit = True
  gain_rel_err_vin = 0.032
  gain_rel_err_vout = 0.032

  meta_candidates = [
      DEFAULT_BASE_DIR
      / "MISURE_UTILI_CATENA/shaper_compensato_Rpz_T5us_200Hz_medie/metadata.json",
  ]
  exp_meta = next((p for p in meta_candidates if p.exists()), None)
  scales = carica_scale_oscilloscopio(exp_meta)

  # Errore casuale dai residui del fit lineare della baseline dello shaper
  # (evita di applicare il rumore dello stadio finale al nodo dello shaper)
  sigma_exp_override = None
  noise_desc = "residui fit lineare baseline shaper compensato"

  comp = get_component_params("shaper_compensato")
  rpz_val = comp.get("Rpz", comp.get("R_pz", None))

  df = pd.read_csv(sync_csv)
  t_s = df["time_s"].to_numpy(dtype=float)

  traces: list[dict[str, object]] = []
  vin_by_label: dict[str, dict[str, float]] = {}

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
            sigma_override=sigma_exp_override,
            sigma_source=noise_desc,
            gain_rel_err_vout=gain_rel_err_vout,
            vscale_vout=scales["CH2"],
            prefer_iminuit=prefer_iminuit,
        )
    )
    if "CH1_exp_V" in df.columns:
      vin_by_label["Sperimentale (CH2)"] = _measure_vin_pulse(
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
      vin_by_label["Simulazione LTspice"] = _measure_vin_pulse(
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
  print(f"Stima errore AC    : {noise_desc}")
  print("-" * 84)

  for tr in traces:
    lbl = str(tr["label"])
    print(f"[{lbl}] - Minimizzatore: {tr['optimizer']}")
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

    vin_info = vin_by_label.get(lbl)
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

  fig = plt.figure(figsize=(9.5, 6.4))
  gs = fig.add_gridspec(2, 1, height_ratios=[2.5, 1.0], hspace=0.14)
  ax_main = fig.add_subplot(gs[0])
  ax_res = fig.add_subplot(gs[1])

  if "CH2_sim_V" in df.columns and traces:
    m_sim = (t_s >= float(traces[0]["t_pre"][0])) & (t_s <= win_stop_s)
    ax_main.plot(
        t_s[m_sim] * 1e6,
        df["CH2_sim_V"].to_numpy(dtype=float)[m_sim] * 1e3,
        "-",
        lw=1.8,
        color="#1f77b4",
        label=r"Sim $V_{\mathrm{out}}$",
    )
  if "CH2_exp_V" in df.columns and traces:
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
        label=rf"Baseline lin. {lbl}",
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
        label=rf"Fit picco ({tr['peak_model']}) {lbl}: $t_p={tr['t_peak_us']:.2f}\,\mu\mathrm{{s}}$",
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
        label=rf"Residui picco {lbl} ($\chi^2_{{\mathrm{{rid}}}}={tr['chi2_red_peak']:.2f}$)",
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