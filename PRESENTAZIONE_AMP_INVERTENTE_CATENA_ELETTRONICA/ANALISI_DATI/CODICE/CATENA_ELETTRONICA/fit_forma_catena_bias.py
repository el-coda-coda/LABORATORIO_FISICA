from __future__ import annotations

import math
from pathlib import Path
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from LabPhysicsTools import plot_typo
from componenti_catena import get_component_params
from metrologia_catena import (
    carica_scale_oscilloscopio,
    minimize_chi2,
    propaga_errore_scala,
    sigma_lsb_from_scale,
    stima_rumore_ch2,
)
from waveform_sync_plot import (
    DEFAULT_BASE_DIR,
    DEFAULT_FIG_SIZE,
    DEFAULT_STYLE_KW,
    DEFAULT_TICKS_KW,
)

try:
  from impostazioni_colori import (
      COLOR_FIT_1,
      COLOR_FIT_2,
      COLOR_VIN_EXP,
      COLOR_VIN_SIM,
      COLOR_VOUT_EXP,
      COLOR_VOUT_SIM,
  )
except ImportError:
  COLOR_VOUT_EXP = "tab:blue"
  COLOR_VOUT_SIM = "#2ca02c"
  COLOR_VIN_EXP = "tab:red"
  COLOR_VIN_SIM = "#2b2b2e"
  COLOR_FIT_1 = "#ff7f0e"
  COLOR_FIT_2 = "#9467bd"

DEFAULT_LEGEND_MARKERSIZE: float = 5.0


def _fmt_val_err_1sig(val: float, err: float, unit: str = "") -> str:
  """Formatta (val ± err) arrotondando l'errore a 1 cifra significativa."""
  if not (np.isfinite(val) and np.isfinite(err)) or err <= 0:
    core = f"{val:.3g}"
  else:
    exp_err = int(math.floor(math.log10(abs(err))))
    err_r = round(err, -exp_err)
    val_r = round(val, -exp_err)
    exp_err = int(math.floor(math.log10(abs(err_r))))
    n_dec = max(0, -exp_err)
    core = f"{val_r:.{n_dec}f} \\pm {err_r:.{n_dec}f}"
  return rf"${core}\,\mathrm{{{unit}}}$" if unit else rf"${core}$"


def _style_axis(ax: plt.Axes) -> None:
  """Applica tacche, griglia, dimensioni tick e spessore bordi coerenti."""
  plot_typo.apply_academic_ticks_and_grid(
      ax, scale_x="linear", scale_y="linear", **DEFAULT_TICKS_KW
  )
  ax.tick_params(
      axis="both", which="major", labelsize=DEFAULT_STYLE_KW["ticksize"]
  )
  for spine in ax.spines.values():
    spine.set_linewidth(1.5)


def _style_legend(
    ax: plt.Axes,
    loc: str = "upper right",
    ncol: int = 1,
) -> None:
  """Applica legenda squadrata con dimensione font e marker coerenti."""
  leg = ax.legend(
      loc=loc,
      fontsize=DEFAULT_STYLE_KW["legendsize"],
      frameon=True,
      fancybox=False,
      facecolor="white",
      edgecolor="black",
      framealpha=1.0,
      borderpad=0.35,
      handlelength=1.5,
      ncol=ncol,
      markerscale=DEFAULT_LEGEND_MARKERSIZE,
  )
  leg.get_frame().set_linewidth(1.2)
  handles = getattr(leg, "legend_handles", getattr(leg, "legendHandles", []))
  for h in handles:
    if hasattr(h, "set_markersize"):
      cur_ms = h.get_markersize()
      if cur_ms and cur_ms > 0:
        h.set_markersize(DEFAULT_LEGEND_MARKERSIZE)
    if hasattr(h, "set_alpha"):
      h.set_alpha(1.0)


def _add_fit_summary_box(
    ax: plt.Axes,
    lines: list[str],
    loc: str = "center right",
    fontsize: float | None = None,
) -> None:
  """Aggiunge un box squadrato con i risultati del fit sul grafico."""
  pos_map = {
      "upper right": (0.98, 0.96, "right", "top"),
      "center right": (0.98, 0.50, "right", "center"),
      "lower right": (0.98, 0.04, "right", "bottom"),
      "upper left": (0.02, 0.96, "left", "top"),
      "center left": (0.02, 0.50, "left", "center"),
      "lower left": (0.02, 0.04, "left", "bottom"),
  }
  x_pos, y_pos, ha, va = pos_map.get(loc, (0.98, 0.50, "right", "center"))
  box_fs = DEFAULT_STYLE_KW["legendsize"] if fontsize is None else fontsize
  ax.text(
      x_pos,
      y_pos,
      "\n".join(lines),
      transform=ax.transAxes,
      fontsize=box_fs,
      ha=ha,
      va=va,
      zorder=5,
      bbox=dict(
          boxstyle="square,pad=0.4",
          facecolor="white",
          edgecolor="black",
          linewidth=1.2,
          alpha=1.0,
      ),
  )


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


def analyze_catena_window(
    t: np.ndarray,
    v_out: np.ndarray,
    label: str,
    win_start_s: float,
    win_stop_s: float,
    base_win_s: tuple[float, float] | None = None,
    fix_slope_zero: bool = True,
    peak_model: str = "cubic",
    peak_fit_frac: float = 0.90,
    sigma_override: float | None = None,
    sigma_source: str = "residui baseline",
    include_lsb_in_fit: bool = False,
    gain_rel_err_vout: float = 0.032,
    vscale_vout: float = float("nan"),
    prefer_iminuit: bool = True,
) -> dict[str, object]:
  """Esegue fit su baseline e fit sul picco tramite minimizzazione del chi^2."""
  valid = np.isfinite(t) & np.isfinite(v_out)
  t = t[valid]
  v_out = v_out[valid]

  # 1. Selezione regione baseline dedicata prima del fronte dell'impulso
  if base_win_s is not None:
    b_start, b_stop = float(base_win_s[0]), float(base_win_s[1])
    pre_mask = (t >= b_start) & (t <= b_stop)
  else:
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

  if fix_slope_zero:
    res_pre_init = v_pre - float(np.mean(v_pre))
    sigma_base_res = float(np.std(res_pre_init, ddof=1))
  else:
    p_init = np.polyfit(dt_pre_us, v_pre, 1)
    res_pre_init = v_pre - np.polyval(p_init, dt_pre_us)
    sigma_base_res = float(np.std(res_pre_init, ddof=2))

  if (
      sigma_override is not None
      and np.isfinite(sigma_override)
      and sigma_override > 0.0
  ):
    sigma_base_v = float(sigma_override)
    sigma_desc = sigma_source
  elif np.isfinite(sigma_base_res) and sigma_base_res > 1e-5:
    sigma_base_v = float(sigma_base_res)
    sigma_desc = (
        "dev. std. baseline (pendenza fissa)"
        if fix_slope_zero
        else "residui fit lineare baseline"
    )
  else:
    sigma_base_v = 1e-4
    sigma_desc = "fallback minimo (0.100 mV)"

  if np.isfinite(vscale_vout) and vscale_vout > 0.0:
    lsb_8bit_v = (8.0 / 256.0) * float(vscale_vout)
    sigma_q = float(sigma_lsb_from_scale(float(vscale_vout)))
    lsb_desc = (
        f"LSB_8bit={lsb_8bit_v*1e3:.3f} mV -> sigma_q={sigma_q*1e3:.4f} mV "
        f"[scala {vscale_vout} V/div, 8-bit]"
    )
  else:
    sigma_q = float("nan")
    lsb_desc = "scala verticale non disponibile per LSB 8-bit"

  sigma_comb = (
      float(np.hypot(sigma_base_v, sigma_q))
      if (np.isfinite(sigma_q) and sigma_q > 0.0)
      else float("nan")
  )
  if np.isfinite(sigma_comb) and sigma_comb > 0.0:
    frac_ac = 100.0 * (sigma_base_v**2) / (sigma_comb**2)
    frac_q = 100.0 * (sigma_q**2) / (sigma_comb**2)
    print(
        f"  [Diagnostica sigma] {label}: "
        f"sigma_AC={sigma_base_v*1e3:.4f} mV ({frac_ac:.1f}% var) | "
        f"sigma_q={sigma_q*1e3:.4f} mV ({frac_q:.1f}% var) -> "
        f"sigma_comb={sigma_comb*1e3:.4f} mV | "
        f"include_lsb_in_fit={include_lsb_in_fit} ({lsb_desc})"
    )
  else:
    print(
        f"  [Diagnostica sigma] {label}: "
        f"sigma_AC={sigma_base_v*1e3:.4f} mV | "
        f"sigma_q=nan ({lsb_desc}) | "
        f"include_lsb_in_fit={include_lsb_in_fit}"
    )

  if include_lsb_in_fit and np.isfinite(sigma_comb) and sigma_comb > 0.0:
    sigma_v = sigma_comb
    sigma_fit_desc = f"{sigma_desc} + {lsb_desc}"
  else:
    sigma_v = sigma_base_v
    sigma_fit_desc = sigma_desc

  # 2. Stima baseline (costante b0 se fix_slope_zero=True, oppure retta b0 + b1*t)
  if fix_slope_zero:
    b0 = float(np.mean(v_pre))
    b1_us = 0.0
    err_b0 = float(sigma_v / np.sqrt(len(v_pre)))
    err_b1_us = 0.0
    pcov_base = np.array([[err_b0**2, 0.0], [0.0, 0.0]], dtype=float)
    chi2_base = float(np.sum(((v_pre - b0) / sigma_v) ** 2))
    dof_base = max(len(v_pre) - 1, 1)
    chi2_red_base = chi2_base / dof_base
    fit_base = {
        "optimizer": "analitico (b1=0)",
        "chi2_min": chi2_base,
        "dof": dof_base,
        "chi2_red": chi2_red_base,
        "p_value": float("nan"),
    }
  else:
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

  v_pre_fit = _linear_model(dt_pre_us, b0, b1_us)
  res_base_mv = (v_pre - v_pre_fit) * 1e3
  sigma_tot_base_mv = np.full_like(res_base_mv, sigma_v * 1e3, dtype=float)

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
        r
        for r in real_roots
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
    err_t_peak = (
        float(np.sqrt(max(float(grad_s @ pcov_pk @ grad_s), 0.0))) * t_half
    )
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

    grad_s = np.array(
        [0.0, -1.0 / (2.0 * c2), c1 / (2.0 * (c2**2))], dtype=float
    )
    grad_v = np.array(
        [1.0, -c1 / (2.0 * c2), (c1**2) / (4.0 * (c2**2))], dtype=float
    )
    err_t_peak = (
        float(np.sqrt(max(float(grad_s @ pcov_pk @ grad_s), 0.0))) * t_half
    )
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

  res_pk_mv = (v_pk_fit - v_pk_model) * 1e3
  sigma_tot_pk_mv = np.full_like(res_pk_mv, sigma_v * 1e3, dtype=float)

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
      "sigma_q_mv": sigma_q * 1e3 if np.isfinite(sigma_q) else float("nan"),
      "lsb_desc": lsb_desc,
      "sigma_desc": sigma_fit_desc,
      "n_pre": int(len(t_pre)),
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
      "v_pre_fit": v_pre_fit,
      "res_base_mv": res_base_mv,
      "sigma_tot_base_mv": sigma_tot_base_mv,
      "t_pk_fit": t_pk_fit,
      "v_pk_fit": v_pk_fit,
      "v_pk_model": v_pk_model,
      "res_pk_mv": res_pk_mv,
      "sigma_tot_pk_mv": sigma_tot_pk_mv,
      "t_w": t_w,
      "v_w": v_w,
  }


def main() -> None:
  plot_typo.setup_academic_style(**DEFAULT_STYLE_KW)
  plt.rcParams["axes.linewidth"] = 1.5

  script_dir = Path(__file__).resolve().parent
  sim_root = DEFAULT_BASE_DIR / "ANALISI_DATI/SIMULAZIONI"
  out_img_dir = DEFAULT_BASE_DIR / "PRESENTAZIONE/IMMAGINI"
  out_img_dir.mkdir(parents=True, exist_ok=True)

  t_pulse = 5.0e-6
  run_name = f"impulso_T{t_pulse*1e6:g}us"
  sync_csv = (
      sim_root
      / "sim_catena_completa_bias/waveforms_synced"
      / f"{run_name}_sync.csv"
  )
  if not sync_csv.exists():
    raise FileNotFoundError(
        f"File sincronizzato non trovato: {sync_csv}\n"
        "Esegui prima sync_catena_completa_bias.py per generarlo."
    )

  print(f"File waveform catena (bias) : {sync_csv}")

  base_win_s: tuple[float, float] | None = (0.5e-6, 3.0e-6)
  fix_slope_zero = False
  win_start_s = 7.0e-6
  win_stop_s = 100.0e-6
  peak_model = "cubic"
  peak_fit_frac = 0.97
  use_external_ch2_noise = True
  include_lsb_in_fit = True
  n_avg_exp = 16
  use_mad_noise = False
  prefer_iminuit = True
  gain_rel_err_vin = 0.032
  gain_rel_err_vout = 0.032

  exp_meta = DEFAULT_BASE_DIR / (
      "MISURE_UTILI_CATENA/STADIO_FINALE_BIASED/stadio_finale_biased_T5us_250Hz_medie"
  )
  scales = carica_scale_oscilloscopio(exp_meta if exp_meta.exists() else None)

  if use_external_ch2_noise:
    sigma_exp_override, noise_desc = stima_rumore_ch2(
        script_dir=script_dir,
        channel="CH2",
        n_avg=n_avg_exp,
        use_mad=use_mad_noise,
    )
  else:
    sigma_exp_override = None
    noise_desc = (
        "dev. std. baseline (pendenza fissa)"
        if fix_slope_zero
        else "residui fit lineare baseline catena (bias)"
    )

  comp = get_component_params(
      "catena_completa_bias",
      overrides={
          "Csh2": 1.63381e-10,
          "Csh1": 1.54047e-10,
          "Cpre": 1.91781e-10,
      },
  )
  vref_val = comp.get("Vref", None)

  df = pd.read_csv(sync_csv)
  t_s = df["time_s"].to_numpy(dtype=float)

  traces: list[dict[str, object]] = []
  vin_by_label: dict[str, dict[str, float]] = {}

  if "CH2_exp_V" in df.columns:
    traces.append(
        analyze_catena_window(
            t=t_s,
            v_out=df["CH2_exp_V"].to_numpy(dtype=float),
            label="Sperimentale (CH2)",
            win_start_s=win_start_s,
            win_stop_s=win_stop_s,
            base_win_s=base_win_s,
            fix_slope_zero=fix_slope_zero,
            peak_model=peak_model,
            peak_fit_frac=peak_fit_frac,
            sigma_override=sigma_exp_override,
            sigma_source=noise_desc,
            include_lsb_in_fit=include_lsb_in_fit,
            gain_rel_err_vout=gain_rel_err_vout,
            vscale_vout=scales["CH2"],
            prefer_iminuit=prefer_iminuit,
        )
    )
    if "CH1_exp_V" in df.columns:
      pre_stop_in = (
          base_win_s[1] if base_win_s is not None else (win_start_s - 2.0e-6)
      )
      vin_by_label["Sperimentale (CH2)"] = _measure_vin_pulse(
          t=t_s,
          v_in=df["CH1_exp_V"].to_numpy(dtype=float),
          pre_stop_s=pre_stop_in,
          gain_rel_err_vin=gain_rel_err_vin,
          vscale_vin=scales["CH1"],
      )

  if "CH2_sim_V" in df.columns:
    traces.append(
        analyze_catena_window(
            t=t_s,
            v_out=df["CH2_sim_V"].to_numpy(dtype=float),
            label="Simulazione LTspice",
            win_start_s=win_start_s,
            win_stop_s=win_stop_s,
            base_win_s=base_win_s,
            fix_slope_zero=fix_slope_zero,
            peak_model=peak_model,
            peak_fit_frac=peak_fit_frac,
            sigma_override=1e-4,
            sigma_source="fallback minimo (sim)",
            include_lsb_in_fit=False,
            gain_rel_err_vout=0.0,
            prefer_iminuit=prefer_iminuit,
        )
    )
    if "CH1_sim_V" in df.columns:
      pre_stop_in = (
          base_win_s[1] if base_win_s is not None else (win_start_s - 2.0e-6)
      )
      vin_by_label["Simulazione LTspice"] = _measure_vin_pulse(
          t=t_s,
          v_in=df["CH1_sim_V"].to_numpy(dtype=float),
          pre_stop_s=pre_stop_in,
          gain_rel_err_vin=0.0,
      )

  base_desc = (
      f"[{base_win_s[0]*1e6:.1f}, {base_win_s[1]*1e6:.1f}] us"
      if base_win_s is not None
      else f"t < {(win_start_s - 2.0e-6)*1e6:.1f} us"
  )

  print("\n" + "=" * 84)
  print(
      f"ANALISI CATENA COMPLETA (BIAS) - MINIMIZZAZIONE CHI^2 ({peak_model.upper()})"
  )
  print(
      f"Baseline: {base_desc} (b1=0: {fix_slope_zero}) | "
      f"Finestra picco: [{win_start_s*1e6:.1f}, {win_stop_s*1e6:.1f}] us | "
      f"Soglia >= {peak_fit_frac*100:.0f}%"
  )
  if vref_val is not None:
    print(f"Parametro Vref     : {vref_val}")
  print(
      f"Scale oscilloscopio: CH1={scales['CH1']} V/div, CH2={scales['CH2']} V/div"
  )
  print(f"Stima errore AC    : {noise_desc}")
  print("-" * 84)

  for tr in traces:
    lbl = str(tr["label"])
    print(f"[{lbl}] - Minimizzatore: {tr['optimizer']}")
    print(
        f"  Punti baseline     : N={tr['n_pre']} | Sigma fit (CH2) = {tr['sigma_v_mv']:.4f} mV ({tr['sigma_desc']})"
    )
    if np.isfinite(float(tr["sigma_q_mv"])):
      print(f"  Stima LSB 8-bit    : {tr['lsb_desc']}")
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

  summary_lines: list[str] = []
  exp_tr = next(
      (tr for tr in traces if "Sperimentale" in str(tr["label"])), None
  )
  if exp_tr is not None:
    b0_str = _fmt_val_err_1sig(
        float(exp_tr["b0_mv"]), float(exp_tr["err_b0_mv"])
    ).strip("$")
    b1_str = _fmt_val_err_1sig(
        float(exp_tr["b1_mv_per_us"]), float(exp_tr["err_b1_mv_per_us"])
    ).strip("$")
    summary_lines = [
        rf"$\mathbf{{\mathrm{{Exp}}}}$ ($\chi^2_{{\nu,\mathrm{{base}}}} = {float(exp_tr['chi2_red_base']):.2f}$, "
        rf"$\chi^2_{{\nu,\mathrm{{picco}}}} = {float(exp_tr['chi2_red_peak']):.2f}$):"
        rf" \\ $b_0 = \left({b0_str}\right)\,\mathrm{{mV}}$"
        rf" \\ $b_1 = \left({b1_str}\right)\,\mathrm{{mV}} / \mu \mathrm{{s}}$"
    ]

  fig = plt.figure(figsize=DEFAULT_FIG_SIZE)
  gs = gridspec.GridSpec(2, 1, height_ratios=[2.8, 1.0])
  gs.update(hspace=0.0)
  ax_main = fig.add_subplot(gs[0, 0])
  ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

  t_plot_min_us = 0.0
  t_plot_max_us = float(win_stop_s) * 1e6

  if "CH2_sim_V" in df.columns and traces:
    m_sim = (t_s >= t_plot_min_us * 1e-6) & (t_s <= t_plot_max_us * 1e-6)
    ax_main.plot(
        t_s[m_sim] * 1e6,
        df["CH2_sim_V"].to_numpy(dtype=float)[m_sim] * 1e3,
        "-",
        lw=2.0,
        color=COLOR_VOUT_SIM,
        label=r"Sim $V_{\mathrm{out}}$",
        zorder=2,
    )
  if "CH2_exp_V" in df.columns and traces:
    m_exp = (t_s >= t_plot_min_us * 1e-6) & (t_s <= t_plot_max_us * 1e-6)
    n_exp_pts = int(np.sum(m_exp))
    ax_main.errorbar(
        t_s[m_exp] * 1e6,
        df["CH2_exp_V"].to_numpy(dtype=float)[m_exp] * 1e3,
        yerr=np.full(n_exp_pts, float(traces[0]["sigma_v_mv"])),
        fmt=".",
        ms=2.2,
        elinewidth=0.6,
        capsize=0,
        color=COLOR_VOUT_EXP,
        label=r"Exp $V_{\mathrm{out}}$",
        zorder=1,
    )

  max_res_abs = 0.0

  for tr in traces:
    lbl = str(tr["label"])
    is_exp = "Sperimentale" in lbl
    col_pk = COLOR_FIT_1 if is_exp else COLOR_FIT_2
    col_base = COLOR_VIN_EXP if is_exp else COLOR_VIN_SIM
    short_tag = "Exp" if is_exp else "Sim"

    t_pre_us = np.asarray(tr["t_pre"], dtype=float) * 1e6
    v_pre_m_mv = np.asarray(tr["v_pre_fit"], dtype=float) * 1e3
    ax_main.plot(
        t_pre_us,
        v_pre_m_mv,
        "--",
        lw=1.8,
        color=col_base,
        label=rf"Baseline lin. ({short_tag})",
        zorder=3,
    )

    t_pk_us = np.asarray(tr["t_pk_fit"], dtype=float) * 1e6
    v_pk_m_mv = np.asarray(tr["v_pk_model"], dtype=float) * 1e3
    ax_main.plot(
        t_pk_us,
        v_pk_m_mv,
        "-",
        lw=2.4,
        color=col_pk,
        label=rf"Fit picco ({short_tag})",
        zorder=4,
    )
    ax_main.plot(
        [tr["t_peak_us"]],
        [tr["v_peak_mv"]],
        "o",
        ms=6.5,
        color=col_pk,
        zorder=5,
    )

    res_base_mv = np.asarray(tr["res_base_mv"], dtype=float)
    sigma_tot_base_mv = np.asarray(tr["sigma_tot_base_mv"], dtype=float)
    ax_res.errorbar(
        t_pre_us,
        res_base_mv,
        yerr=sigma_tot_base_mv,
        fmt=".",
        ms=2.2,
        elinewidth=0.6,
        capsize=0,
        color=col_base,
        label=rf"Res. baseline ({short_tag})",
        zorder=2,
    )

    res_pk_mv = np.asarray(tr["res_pk_mv"], dtype=float)
    sigma_tot_pk_mv = np.asarray(tr["sigma_tot_pk_mv"], dtype=float)
    ax_res.errorbar(
        t_pk_us,
        res_pk_mv,
        yerr=sigma_tot_pk_mv,
        fmt=".",
        ms=2.5,
        elinewidth=0.6,
        capsize=0,
        color=col_pk,
        label=rf"Res. picco ({short_tag})",
        zorder=3,
    )

    if res_base_mv.size > 0:
      max_res_abs = max(
          max_res_abs, float(np.max(np.abs(res_base_mv) + sigma_tot_base_mv))
      )
    if res_pk_mv.size > 0:
      max_res_abs = max(
          max_res_abs, float(np.max(np.abs(res_pk_mv) + sigma_tot_pk_mv))
      )

  ax_res.axhline(0.0, color=COLOR_VIN_SIM, lw=1.0, ls="--", zorder=1)

  _style_axis(ax_main)
  _style_axis(ax_res)
  ax_main.tick_params(axis="x", labelbottom=False)

  ax_main.set_xlim(t_plot_min_us, t_plot_max_us)
  ax_res.set_xlim(t_plot_min_us, t_plot_max_us)

  if traces:
    y_top_max = max(
        float(np.max(np.asarray(tr["v_w"], dtype=float))) * 1e3
        for tr in traces
    )
    y_bot_min = min(
        float(np.min(np.asarray(tr["v_w"], dtype=float))) * 1e3
        for tr in traces
    )
    y_low = min(-5.0, math.floor((y_bot_min - 20.0) / 10.0) * 10.0)
    y_high = max(165.0, math.ceil((y_top_max + 20.0) / 10.0) * 10.0)
    ax_main.set_ylim(y_low, y_high)

  if max_res_abs > 0.0:
    ax_res.set_ylim(-1.25 * max_res_abs, 1.25 * max_res_abs)
  ax_res.yaxis.set_major_locator(
      ticker.MaxNLocator(nbins=3, symmetric=True, prune="both")
  )

  ax_main.set_ylabel(
      r"$V_{\mathrm{out}}$ $[\mathrm{mV}]$",
      fontsize=DEFAULT_STYLE_KW["labelsize"],
  )
  ax_res.set_ylabel(
      r"Residui $[\mathrm{mV}]$",
      fontsize=DEFAULT_STYLE_KW["labelsize"],
  )
  ax_res.set_xlabel(
      r"Tempo $t$ $[\mu\mathrm{s}]$",
      fontsize=DEFAULT_STYLE_KW["labelsize"],
  )

  _style_legend(ax_main, loc="upper right", ncol=2)
  _style_legend(ax_res, loc="upper right", ncol=2)
  """
  if summary_lines:
    _add_fit_summary_box(
        ax_main,
        summary_lines,
        loc="center right",
        fontsize=DEFAULT_STYLE_KW["legendsize"],
    )
  """
  out_png = out_img_dir / f"catena_bias_fit_chi2_{peak_model}.png"
  fig.tight_layout(pad=0.35)
  fig.savefig(
      out_png,
      format="png",
      bbox_inches="tight",
      pad_inches=0.08,
      dpi=300,
  )
  print(f"[OK] Grafico salvato in: {out_png}")
  plt.show()


if __name__ == "__main__":
  main()