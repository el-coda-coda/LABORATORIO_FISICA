from __future__ import annotations

import math
from pathlib import Path
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from LabPhysicsTools import plot_typo
from LabPhysicsTools.chi_squared_fit import FitPipeline
from componenti_catena import get_component_params
from metrologia_catena import (
    carica_scale_oscilloscopio,
    get_num_avg,
    get_time_digit_errors,
    get_voltage_digit_errors,
    propaga_errore_scala,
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

def _estimate_lsb_from_trace(
    v: np.ndarray,
    fallback_lsb: float | None = None,
    min_step_tol: float = 1e-6,
    quantile: float | None = None,
) -> float:
  """Stima l'LSB empirico come minima variazione verticale non nulla sull'intera traccia.

  Se `quantile` è impostato (es. 0.01), usa quel quantile sulle differenze
  maggiori di `min_step_tol` per ridurre l'effetto di eventuali micro-fluttuazioni;
  se `quantile` è None, usa il minimo strettamente maggiore di `min_step_tol`.
  """
  v_arr = np.asarray(v, dtype=float)
  v_arr = v_arr[np.isfinite(v_arr)]
  if v_arr.size < 2:
    return float(fallback_lsb) if fallback_lsb is not None else float("nan")

  diffs = np.abs(np.diff(v_arr))
  pos_diffs = diffs[diffs > min_step_tol]
  if pos_diffs.size == 0:
    return float(fallback_lsb) if fallback_lsb is not None else float("nan")

  if quantile is not None and 0.0 < quantile < 1.0:
    lsb_est = float(np.quantile(pos_diffs, quantile))
  else:
    lsb_est = float(np.min(pos_diffs))

  if not np.isfinite(lsb_est) or lsb_est <= 0.0:
    return float(fallback_lsb) if fallback_lsb is not None else float("nan")
  return lsb_est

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


def _measure_vin_pulse(
    t: np.ndarray,
    v_in: np.ndarray | None,
    pre_stop_s: float,
    gain_rel_err_vin: float,
    vscale_vin: float = float("nan"),
    sigma_y_vin: float | None = None,
    sigma_x_vin: float | None = None,
) -> dict[str, float]:
  """Estrae ampiezza impulso dV_in e istante a mezza altezza t_50%_in sul fronte di discesa di CH1."""
  nan_res = {
      "dv_in_mv": float("nan"),
      "err_dv_in_stat_mv": float("nan"),
      "err_dv_in_sys_mv": float("nan"),
      "err_dv_in_tot_mv": float("nan"),
      "t_fall50_s": float("nan"),
      "err_t_fall50_s": float("nan"),
  }
  if v_in is None or not np.any(np.isfinite(v_in)):
    return nan_res

  valid = np.isfinite(t) & np.isfinite(v_in)
  t = t[valid]
  v_in = v_in[valid]

  pre_mask = t < pre_stop_s
  if np.sum(pre_mask) < 10:
    pre_mask = np.zeros_like(t, dtype=bool)
    pre_mask[: max(10, len(t) // 10)] = True

  v_base_in = float(np.mean(v_in[pre_mask]))
  std_base_in = (
      float(sigma_y_vin)
      if (
          sigma_y_vin is not None
          and np.isfinite(sigma_y_vin)
          and sigma_y_vin > 0.0
      )
      else float(np.std(v_in[pre_mask], ddof=1))
  )
  err_base_in = std_base_in / np.sqrt(max(int(np.sum(pre_mask)), 1))

  idx_min_raw = int(np.argmin(v_in))
  v_min_raw = float(v_in[idx_min_raw])
  dv_raw = v_min_raw - v_base_in
  if abs(dv_raw) < 1e-6:
    return nan_res

  plat_mask = v_in <= (v_base_in + 0.80 * dv_raw)
  if np.sum(plat_mask) >= 5:
    v_plat = float(np.mean(v_in[plat_mask]))
    std_plat = (
        float(sigma_y_vin)
        if (
            sigma_y_vin is not None
            and np.isfinite(sigma_y_vin)
            and sigma_y_vin > 0.0
        )
        else float(np.std(v_in[plat_mask], ddof=1))
    )
    err_plat = std_plat / np.sqrt(np.sum(plat_mask))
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

  v_half = v_base_in + 0.50 * dv_in
  t_seg = t[: idx_min_raw + 1]
  v_seg = v_in[: idx_min_raw + 1]
  crossings = np.flatnonzero((v_seg[:-1] >= v_half) & (v_seg[1:] <= v_half))

  if len(crossings) > 0:
    i_cross = int(crossings[0])
    dv_step = float(v_seg[i_cross + 1] - v_seg[i_cross])
    dt_step = float(t_seg[i_cross + 1] - t_seg[i_cross])
    if abs(dv_step) > 1e-15:
      frac = float(np.clip((v_half - v_seg[i_cross]) / dv_step, 0.0, 1.0))
    else:
      frac = 0.5
    t_fall50 = float(t_seg[i_cross] + frac * dt_step)
    slope_abs = abs(dv_step) / max(dt_step, 1e-15)
    err_t_noise = std_base_in / max(slope_abs, 1e-12)
    err_t_digit = (
        float(sigma_x_vin)
        if (
            sigma_x_vin is not None
            and np.isfinite(sigma_x_vin)
            and sigma_x_vin > 0.0
        )
        else (0.5 * dt_step)
    )
    err_t_fall50 = float(np.hypot(err_t_digit, err_t_noise))
  else:
    t_fall50 = float("nan")
    err_t_fall50 = float("nan")

  return {
      "dv_in_mv": dv_in * 1e3,
      "err_dv_in_stat_mv": err_stat * 1e3,
      "err_dv_in_sys_mv": err_sys * 1e3,
      "err_dv_in_tot_mv": err_tot * 1e3,
      "t_fall50_s": t_fall50,
      "err_t_fall50_s": err_t_fall50,
  }


def analyze_shaper_window(
    t: np.ndarray,
    v_out: np.ndarray,
    label: str,
    win_start_s: float,
    win_stop_s: float,
    peak_model: str = "cubic",
    peak_fit_frac: float = 0.90,
    sigma_y_override: float | None = None,
    sigma_x_override: float | None = None,
    sigma_source: str = "residui fit lineare baseline",
    gain_rel_err_vout: float = 0.032,
    vscale_vout: float = float("nan"),
    run_minos: bool = True,
    verbose_fit: bool = True,
) -> dict[str, object]:
  """Esegue fit lineare su baseline e fit ODR sul picco tramite FitPipeline."""
  valid = np.isfinite(t) & np.isfinite(v_out)
  t = t[valid]
  v_out = v_out[valid]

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

  if (
      sigma_y_override is not None
      and np.isfinite(sigma_y_override)
      and sigma_y_override > 0.0
  ):
    sigma_v = float(sigma_y_override)
    sigma_desc = sigma_source
  elif np.isfinite(sigma_base_res) and sigma_base_res > 1e-5:
    sigma_v = float(sigma_base_res)
    sigma_desc = "residui fit lineare baseline"
  else:
    sigma_v = 1e-4
    sigma_desc = "fallback minimo (0.100 mV)"

  if (
      sigma_x_override is not None
      and np.isfinite(sigma_x_override)
      and sigma_x_override > 0.0
  ):
    sigma_t = float(sigma_x_override)
  else:
    sigma_t = 0.0

  err_x_pre_us = np.full_like(dt_pre_us, sigma_t * 1.0e6, dtype=float)
  err_y_pre = np.full_like(v_pre, sigma_v, dtype=float)
  pip_base = FitPipeline(
      model=_linear_model,
      param_names=["b0", "b1_us"],
      p0=[float(np.mean(v_pre)), 0.0],
      run_minos=run_minos,
      verbose=False,
  )
  fit_base = pip_base.fit(
      x=dt_pre_us,
      y=v_pre,
      err_x=err_x_pre_us,
      err_y=err_y_pre,
      odr_lin_Newton=True,
  )
  b0 = float(fit_base["b0"].valore)
  b1_us = float(fit_base["b1_us"].valore)
  pcov_base = np.asarray(fit_base.covariance, dtype=float)
  err_b0 = float(fit_base["b0"].err_hesse)
  err_b1_us = float(fit_base["b1_us"].err_hesse)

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

  err_s_pk = np.full_like(s_pk, sigma_t / t_half, dtype=float)
  err_y_pk = np.full_like(v_pk_fit, sigma_v, dtype=float)

  model_name = peak_model.strip().lower()
  if model_name in ("cubic", "cubica", "poly3"):
    p0_cub = [v_max_raw, 0.0, -max(dv_raw * (1.0 - peak_fit_frac), 1e-4), 0.0]
    pip_pk = FitPipeline(
        model=_cubic_model,
        param_names=["c0", "c1", "c2", "c3"],
        p0=p0_cub,
        run_minos=run_minos,
        verbose=verbose_fit,
    )
    fit_pk = pip_pk.fit(
        x=s_pk,
        y=v_pk_fit,
        err_x=err_s_pk,
        err_y=err_y_pk,
        odr_lin_Newton=True,
    )
    c0 = float(fit_pk["c0"].valore)
    c1 = float(fit_pk["c1"].valore)
    c2 = float(fit_pk["c2"].valore)
    c3 = float(fit_pk["c3"].valore)
    pcov_pk = np.asarray(fit_pk.covariance, dtype=float)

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
    pip_pk = FitPipeline(
        model=_parabola_model,
        param_names=["c0", "c1", "c2"],
        p0=[v_max_raw, 0.0, -drop_init],
        limits={"c2": (None, -1e-9)},
        run_minos=run_minos,
        verbose=verbose_fit,
    )
    fit_pk = pip_pk.fit(
        x=s_pk,
        y=v_pk_fit,
        err_x=err_s_pk,
        err_y=err_y_pk,
        odr_lin_Newton=True,
    )
    c0 = float(fit_pk["c0"].valore)
    c1 = float(fit_pk["c1"].valore)
    c2 = float(fit_pk["c2"].valore)
    pcov_pk = np.asarray(fit_pk.covariance, dtype=float)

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
    pip_pk = FitPipeline(
        model=_lorentzian_model,
        param_names=["y0", "amp", "s_peak", "gamma"],
        p0=[v_base_at_raw, dv_raw, s_raw, 2.0],
        limits={
            "y0": (-5.0, 5.0),
            "amp": (0.0, 10.0),
            "s_peak": (-1.5, 1.5),
            "gamma": (1e-3, 50.0),
        },
        run_minos=run_minos,
        verbose=verbose_fit,
    )
    fit_pk = pip_pk.fit(
        x=s_pk,
        y=v_pk_fit,
        err_x=err_s_pk,
        err_y=err_y_pk,
        odr_lin_Newton=True,
    )
    y0_l = float(fit_pk["y0"].valore)
    amp_l = float(fit_pk["amp"].valore)
    s_star = float(fit_pk["s_peak"].valore)
    gamma_l = float(fit_pk["gamma"].valore)
    pcov_pk = np.asarray(fit_pk.covariance, dtype=float)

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

  return {
      "label": label,
      "optimizer": f"{fit_pk.metodo_init} + iminuit",
      "peak_model": model_name,
      "sigma_v_mv": sigma_v * 1e3,
      "sigma_t_ns": sigma_t * 1e9,
      "sigma_desc": sigma_desc,
      "b0_mv": b0 * 1e3,
      "err_b0_mv": err_b0 * 1e3,
      "b1_mv_per_us": b1_us * 1e3,
      "err_b1_mv_per_us": err_b1_us * 1e3,
      "chi2_base": float(fit_base.chi2),
      "dof_base": int(fit_base.dof),
      "chi2_red_base": float(fit_base.chi2_rid),
      "pval_base": float(fit_base.p_value),
      "v_base_at_peak_mv": v_base_at_peak * 1e3,
      "err_v_base_stat_mv": err_v_base_stat * 1e3,
      "t_peak_us": t_peak * 1e6,
      "err_t_peak_ns": err_t_peak * 1e9,
      "v_peak_mv": v_peak * 1e3,
      "err_v_peak_stat_mv": err_v_peak_stat * 1e3,
      "chi2_peak": float(fit_pk.chi2),
      "dof_peak": int(fit_pk.dof),
      "chi2_red_peak": float(fit_pk.chi2_rid),
      "pval_peak": float(fit_pk.p_value),
      "dv_peak_mv": dv_peak * 1e3,
      "err_dv_stat_mv": err_dv_stat * 1e3,
      "err_dv_sys_mv": err_dv_sys * 1e3,
      "err_dv_tot_mv": err_dv_tot * 1e3,
      "t_pre": t_pre,
      "v_pre_fit": _linear_model(dt_pre_us, b0, b1_us),
      "res_base_mv": np.asarray(fit_base.residui, dtype=float) * 1e3,
      "sigma_tot_base_mv": np.asarray(fit_base.sigma_tot, dtype=float) * 1e3,
      "t_pk_fit": t_pk_fit,
      "v_pk_fit": v_pk_fit,
      "v_pk_model": v_pk_model,
      "res_pk_mv": np.asarray(fit_pk.residui, dtype=float) * 1e3,
      "sigma_tot_pk_mv": np.asarray(fit_pk.sigma_tot, dtype=float) * 1e3,
      "err_x_us": sigma_t * 1e6,
      "err_y_mv": sigma_v * 1e3,
      "t_w": t_w,
      "v_w": v_w,
  }


def main() -> None:
  plot_typo.setup_academic_style(**DEFAULT_STYLE_KW)
  plt.rcParams["axes.linewidth"] = 1.5

  sim_root = DEFAULT_BASE_DIR / "ANALISI_DATI/SIMULAZIONI"
  out_img_dir = DEFAULT_BASE_DIR / "PRESENTAZIONE/IMMAGINI"
  out_img_dir.mkdir(parents=True, exist_ok=True)

  sync_csv = (
      sim_root / "sim_shaper_compensato/waveforms_synced/impulso_T5us_sync.csv"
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
  run_minos = True
  verbose_fit = True
  gain_rel_err_vin = 0.032
  gain_rel_err_vout = 0.032

  exp_dir_candidates = [
      DEFAULT_BASE_DIR
      / "MISURE_UTILI_CATENA/SHAPER/shaper_compensato_Rpz_T5us_200Hz_medie",
      DEFAULT_BASE_DIR
      / "MISURE_UTILI_CATENA/shaper_compensato_Rpz_T5us_200Hz_medie",
  ]
  exp_dir = next(
      (p for p in exp_dir_candidates if p.exists()), exp_dir_candidates[0]
  )
  print(f"Exp dir                      : {exp_dir}")

  n_avg_exp = get_num_avg(exp_dir)
  sigma_ch2 = get_voltage_digit_errors(
      dir_waveform=exp_dir,
      n_avg=n_avg_exp,
      ch="CH2",
  )
  try:
    sigma_ch1 = get_voltage_digit_errors(
        dir_waveform=exp_dir,
        n_avg=n_avg_exp,
        ch="CH1",
    )
  except Exception:
    sigma_ch1 = float("nan")

  scales = carica_scale_oscilloscopio(exp_dir)
  try:
    xincr_s, sigma_t = get_time_digit_errors(dir_metadata=exp_dir, channel="CH2")
  except KeyError:
    xincr_s, sigma_t = get_time_digit_errors(dir_metadata=exp_dir, channel="CH1")

  sigma_y_exp = float(sigma_ch2)
  sigma_x_exp = float(sigma_t)
  noise_desc = (
      f"digit+rumore ({exp_dir.name}, N_avg={n_avg_exp}): "
      f"sigma_y={sigma_y_exp*1e3:.4f} mV, sigma_x={sigma_x_exp*1e9:.2f} ns "
      f"(xincr={xincr_s*1e9:.1f} ns)"
  )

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
            sigma_y_override=sigma_y_exp,
            sigma_x_override=sigma_x_exp,
            sigma_source=noise_desc,
            gain_rel_err_vout=gain_rel_err_vout,
            vscale_vout=scales["CH2"],
            run_minos=run_minos,
            verbose_fit=verbose_fit,
        )
    )
    if "CH1_exp_V" in df.columns:
      vin_by_label["Sperimentale (CH2)"] = _measure_vin_pulse(
          t=t_s,
          v_in=df["CH1_exp_V"].to_numpy(dtype=float),
          pre_stop_s=win_start_s - 2.0e-6,
          gain_rel_err_vin=gain_rel_err_vin,
          vscale_vin=scales["CH1"],
          sigma_y_vin=float(sigma_ch1) if np.isfinite(sigma_ch1) else None,
          sigma_x_vin=sigma_x_exp,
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
            sigma_y_override=None,
            sigma_x_override=0.0,
            sigma_source="fallback minimo (sim)",
            gain_rel_err_vout=0.0,
            run_minos=run_minos,
            verbose_fit=verbose_fit,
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
  print(f"ANALISI SHAPER COMPENSATO - FIT ODR / IMINUIT ({peak_model.upper()})")
  print(
      f"Finestra attiva    : [{win_start_s*1e6:.1f}, {win_stop_s*1e6:.1f}] us "
      f"| Soglia picco >= {peak_fit_frac*100:.0f}%"
  )
  if rpz_val is not None:
    print(f"Parametro Rpz      : {rpz_val}")
  print(
      f"Scale oscilloscopio: CH1={scales['CH1']} V/div, CH2={scales['CH2']} V/div"
  )
  print(f"Stima errori reali : {noise_desc}")
  print("-" * 84)

  for tr in traces:
    lbl = str(tr["label"])

    print(f"[{lbl}] - Minimizzatore: {tr['optimizer']}")
    print(
        f"  Errori ODR (CH2)   : sigma_y = {tr['sigma_v_mv']:.4f} mV, "
        f"sigma_x = {tr['sigma_t_ns']:.2f} ns ({tr['sigma_desc']})"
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
        f"  Fit picco          : chi2/dof = {tr['chi2_peak']:.1f}/{tr['dof_peak']} "
        f"(chi2_rid={tr['chi2_red_peak']:.2f}, p={tr['pval_peak']:.3f})"
    )
    print(
        f"  Quota assoluta Vpk : V_peak = {tr['v_peak_mv']:.3f} +/- {tr['err_v_peak_stat_mv']:.3f} mV (stat)"
    )
    print(
        f"  Ampiezza netta dV  : {tr['dv_peak_mv']:.3f} +/- {tr['err_dv_stat_mv']:.3f} (stat) "
        f"+/- {tr['err_dv_sys_mv']:.3f} (sys) -> +/- {tr['err_dv_tot_mv']:.3f} mV (tot)"
    )

    vin_info = vin_by_label.get(lbl)
    if vin_info is not None:
      t_fall50_s = float(vin_info.get("t_fall50_s", float("nan")))
      err_t_fall50_s = float(vin_info.get("err_t_fall50_s", float("nan")))
      if np.isfinite(t_fall50_s):
        dt_peak_rel_us = float(tr["t_peak_us"]) - t_fall50_s * 1e6
        err_dt_peak_rel_us = float(
            np.hypot(float(tr["err_t_peak_ns"]) / 1e3, err_t_fall50_s * 1e6)
        )
        print(
            f"  t_50% discesa CH1  : {t_fall50_s*1e6:.4f} +/- {err_t_fall50_s*1e6:.4f} us | "
            f"dt_picco = {dt_peak_rel_us:.4f} +/- {err_dt_peak_rel_us:.4f} us"
        )

      if np.isfinite(vin_info["dv_in_mv"]):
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
    # Qui usa l'errore totale; se vuoi solo lo statistico sostituisci err_dv_tot_mv con err_dv_stat_mv
    dv_str = _fmt_val_err_1sig(
        float(exp_tr["dv_peak_mv"]), float(exp_tr["err_dv_tot_mv"])
    ).strip("$")
    summary_lines = [
        rf"$\mathbf{{\mathrm{{Exp}}}}$ ($\chi^2_{{\nu,\mathrm{{base}}}} = {float(exp_tr['chi2_red_base']):.2f}$, "
        rf"$\chi^2_{{\nu,\mathrm{{picco}}}} = {float(exp_tr['chi2_red_peak']):.2f}$):"
        rf" \\ $q_\mathrm{{bl}} = \left({b0_str}\right)\,\mathrm{{mV}}$"
        rf" \\ $m_\mathrm{{bl}} = \left({b1_str}\right)\,\mathrm{{mV}} / \mu \mathrm{{s}}$"
        rf" \\ $\Delta V = \left({dv_str}\right)\,\mathrm{{mV}}$"
    ]

  fig = plt.figure(figsize=DEFAULT_FIG_SIZE)
  gs = gridspec.GridSpec(2, 1, height_ratios=[2.8, 1.0])
  gs.update(hspace=0.0)
  ax_main = fig.add_subplot(gs[0, 0])
  ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

  t_plot_min_us = 0.0
  t_plot_max_us = float(np.nanmax(t_s)) * 1e6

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
        xerr=np.full(n_exp_pts, sigma_x_exp * 1e6) if sigma_x_exp > 0.0 else None,
        yerr=np.full(n_exp_pts, sigma_y_exp * 1e3),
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

    err_x_pk_us = float(tr["err_x_us"])

    res_base_mv = np.asarray(tr["res_base_mv"], dtype=float)
    sigma_tot_base_mv = np.asarray(tr["sigma_tot_base_mv"], dtype=float)
    ax_res.errorbar(
        t_pre_us,
        res_base_mv,
        xerr=np.full_like(t_pre_us, err_x_pk_us) if err_x_pk_us > 0.0 else None,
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
        xerr=np.full_like(t_pk_us, err_x_pk_us) if err_x_pk_us > 0.0 else None,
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

  ax_main.set_xlim(t_plot_min_us, 100)
  ax_res.set_xlim(t_plot_min_us, 100)

  if traces:
    y_top_max = max(
        float(np.max(np.asarray(tr["v_w"], dtype=float))) * 1e3
        for tr in traces
    )
    ax_main.set_ylim(
        -5.0, max(165.0, math.ceil((y_top_max + 20.0) / 10.0) * 10.0)
    )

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

  if summary_lines:
    _add_fit_summary_box(
        ax_main,
        summary_lines,
        loc="upper left",
        fontsize=DEFAULT_STYLE_KW["legendsize"],
    )

  out_png = out_img_dir / f"shaper_comp_fit_chi2_{peak_model}.png"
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