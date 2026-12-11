from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from LabPhysicsTools import plot_typo
from LabPhysicsTools.chi_squared_fit import FitPipeline
from componenti_catena import get_component_params
from metrologia_catena import (
    DEFAULT_NOISE_DIR,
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
    extract_waveform,
)

try:
  from impostazioni_colori import (
      COLOR_FIT_1,
      COLOR_FIT_2,
      COLOR_VOUT_EXP,
      COLOR_VOUT_SIM,
  )
except ImportError:
  COLOR_VOUT_EXP = "tab:blue"
  COLOR_VOUT_SIM = "#2ca02c"
  COLOR_FIT_1 = "#ff7f0e"
  COLOR_FIT_2 = "#9467bd"

DEFAULT_LEGEND_MARKERSIZE: float = 5.0


def _set_legend_round_markers(
    legend, markerscale: float = DEFAULT_LEGEND_MARKERSIZE
) -> None:
  """Imposta cornice squadrata e dimensione dei marker nelle voci di legenda."""
  if legend is None:
    return
  legend.get_frame().set_linewidth(1.2)
  handles = getattr(
      legend, "legend_handles", getattr(legend, "legendHandles", [])
  )
  for h in handles:
    if hasattr(h, "set_markersize"):
      cur_ms = h.get_markersize()
      if cur_ms and cur_ms > 0:
        h.set_markersize(markerscale)
    if hasattr(h, "set_alpha"):
      h.set_alpha(1.0)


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


def _exp_decay(
    t: np.ndarray, v_base: float, amp: float, tau_f: float
) -> np.ndarray:
  """Modello esponenziale di scarica del preamplificatore (t riferito a t0)."""
  return v_base + amp * np.exp(-t / tau_f)


def _measure_risetime_10_90(
    t: np.ndarray, v: np.ndarray, v_base: float, v_peak: float, t_peak: float
) -> tuple[float, float]:
  """Calcola il tempo di salita 10%-90% sul fronte principale e il polo alto f_H."""
  dv = v_peak - v_base
  if dv <= 0.0:
    return float("nan"), float("nan")

  mask_rise = t <= t_peak
  t_r = t[mask_rise]
  v_r = v[mask_rise]
  if len(t_r) < 4:
    return float("nan"), float("nan")

  v10 = v_base + 0.10 * dv
  v90 = v_base + 0.90 * dv

  idx10 = np.flatnonzero((v_r[:-1] <= v10) & (v_r[1:] > v10))
  idx90 = np.flatnonzero((v_r[:-1] <= v90) & (v_r[1:] > v90))
  if len(idx10) == 0 or len(idx90) == 0:
    return float("nan"), float("nan")

  i10 = int(idx10[-1])
  i90 = int(idx90[0])
  t10 = t_r[i10] + (v10 - v_r[i10]) / max(v_r[i10 + 1] - v_r[i10], 1e-15) * (
      t_r[i10 + 1] - t_r[i10]
  )
  t90 = t_r[i90] + (v90 - v_r[i90]) / max(v_r[i90 + 1] - v_r[i90], 1e-15) * (
      t_r[i90 + 1] - t_r[i90]
  )

  tr_10_90 = float(t90 - t10)
  f_high = float(0.35 / tr_10_90) if tr_10_90 > 0.0 else float("nan")
  return tr_10_90, f_high


def analyze_trace(
    t: np.ndarray,
    v_out: np.ndarray,
    v_in: np.ndarray | None,
    c_pre_nom: float,
    r_f_nom: float,
    label: str,
    sigma_y_override: float | None = None,
    sigma_x_override: float | None = None,
    sigma_source: str = "baseline pre-trigger",
    min_sigma_fallback: float = 1e-4,
    tail_guard_s: float = 2.5e-6,
    fit_start_s: float | None = None,
    fit_end_s: float | None = None,
    gain_rel_err: float = 0.032,
    vscale_vout: float = float("nan"),
    run_minos: bool = True,
    verbose_fit: bool = True,
) -> dict[str, object]:
  """Estrae baseline, picco, rise time, tau_f, polo dominante e fit ODR."""
  valid = np.isfinite(t) & np.isfinite(v_out)
  t = t[valid]
  v_out = v_out[valid]
  if v_in is not None:
    v_in = v_in[valid]

  # 1. Stima baseline pre-trigger (t < -1 us) e rumore sigma_base
  pre_mask = t < -1.0e-6
  if np.sum(pre_mask) >= 10:
    v_base = float(np.mean(v_out[pre_mask]))
    sigma_base = float(np.std(v_out[pre_mask], ddof=1))
  else:
    n_pre = max(10, int(0.05 * len(t)))
    v_base = float(np.mean(v_out[:n_pre]))
    sigma_base = float(np.std(v_out[:n_pre], ddof=1))

  if (
      sigma_y_override is not None
      and np.isfinite(sigma_y_override)
      and sigma_y_override > 0.0
  ):
    sigma_y_fit = float(sigma_y_override)
    sigma_used_desc = sigma_source
  elif np.isfinite(sigma_base) and sigma_base > min_sigma_fallback:
    sigma_y_fit = float(sigma_base)
    sigma_used_desc = "baseline pre-trigger"
  else:
    sigma_y_fit = float(min_sigma_fallback)
    sigma_used_desc = f"fallback minimo ({min_sigma_fallback*1e3:.3f} mV)"

  if (
      sigma_x_override is not None
      and np.isfinite(sigma_x_override)
      and sigma_x_override > 0.0
  ):
    sigma_x_fit = float(sigma_x_override)
  else:
    sigma_x_fit = 0.0

  # 2. Ricerca del picco e propagazione errore di scala su dV_out
  idx_peak = int(np.argmax(v_out))
  t_peak = float(t[idx_peak])
  v_peak = float(v_out[idx_peak])
  dv_out = v_peak - v_base

  err_dv_stat = float(
      np.hypot(sigma_y_fit, sigma_base / np.sqrt(max(int(np.sum(pre_mask)), 1)))
  )
  err_dv_sys, err_dv_tot = propaga_errore_scala(
      dv=dv_out,
      err_stat=err_dv_stat,
      gain_rel_err=gain_rel_err,
      vscale=vscale_vout,
  )

  dv_in = float("nan")
  if v_in is not None and np.any(np.isfinite(v_in)):
    vin_base = float(np.nanmean(v_in[pre_mask])) if np.any(pre_mask) else 0.0
    dv_in = float(np.nanmin(v_in) - vin_base)

  # 3. Tempo di salita 10%-90% e polo ad alta frequenza
  tr_10_90, f_high = _measure_risetime_10_90(t, v_out, v_base, v_peak, t_peak)

  # 4. Fit esponenziale ODR (errori sia su x sia su y) sulla finestra scelta
  t_fit_start = (
      float(fit_start_s)
      if fit_start_s is not None
      else (t_peak + tail_guard_s)
  )
  t_fit_stop = (
      min(float(t[-1]), float(fit_end_s))
      if fit_end_s is not None
      else float(t[-1])
  )
  fit_mask = (t >= t_fit_start) & (t <= t_fit_stop)

  # Porzione completa da plottare (inclusa salita + coda fino a t_fit_stop)
  plot_mask = t <= t_fit_stop
  t_plot = t[plot_mask]
  v_plot = v_out[plot_mask]

  t_fit = t[fit_mask]
  v_fit = v_out[fit_mask]
  t0 = float(t_fit[0])
  dt_fit = t_fit - t0

  amp0 = max(float(v_fit[0] - v_base), 1e-3)
  tau0 = (
      r_f_nom * c_pre_nom
      if np.isfinite(r_f_nom) and np.isfinite(c_pre_nom) and r_f_nom * c_pre_nom > 0.0
      else 100.0e-6
  )

  err_x_arr = np.full_like(dt_fit, sigma_x_fit, dtype=float)
  err_y_arr = np.full_like(v_fit, sigma_y_fit, dtype=float)

  pipeline = FitPipeline(
      model=_exp_decay,
      param_names=["v_base", "amp", "tau_f"],
      p0=[v_base, amp0, tau0],
      limits={
          "v_base": (-1.0, 1.0),
          "amp": (0.0, 10.0),
          "tau_f": (1e-7, 1e-1),
      },
      run_minos=run_minos,
      verbose=verbose_fit,
  )
  fit_res = pipeline.fit(
      x=dt_fit,
      y=v_fit,
      err_x=err_x_arr,
      err_y=err_y_arr,
      odr_lin_Newton=True,
  )

  v_base_fit = float(fit_res["v_base"].valore)
  amp_fit = float(fit_res["amp"].valore)
  tau_f = float(fit_res["tau_f"].valore)

  err_vbase = float(fit_res["v_base"].err_hesse)
  err_amp = float(fit_res["amp"].err_hesse)
  err_tau = float(fit_res["tau_f"].err_hesse)

  chi2_val = float(fit_res.chi2)
  dof = int(fit_res.dof)
  chi2_red = float(fit_res.chi2_rid)
  p_val = float(fit_res.p_value)

  # 5. Polo dominante f_p = 1 / (2 * pi * tau_f)
  f_pole = 1.0 / (2.0 * np.pi * tau_f)
  err_f_pole = f_pole * (err_tau / tau_f)

  v_model = _exp_decay(dt_fit, v_base_fit, amp_fit, tau_f)
  res = np.asarray(fit_res.residui, dtype=float)
  sigma_tot = np.asarray(fit_res.sigma_tot, dtype=float)
  rms_mv = float(np.sqrt(np.mean(res**2)) * 1e3)

  return {
      "label": label,
      "optimizer": f"{fit_res.metodo_init} + iminuit",
      "plot_start_us": float(t_plot[0]) * 1e6,
      "fit_start_us": float(t_fit[0]) * 1e6,
      "fit_stop_us": float(t_fit[-1]) * 1e6,
      "v_base_mv": v_base * 1e3,
      "sigma_base_mv": sigma_base * 1e3,
      "sigma_y_fit_mv": sigma_y_fit * 1e3,
      "sigma_x_fit_ns": sigma_x_fit * 1e9,
      "sigma_used_desc": sigma_used_desc,
      "t_peak_us": t_peak * 1e6,
      "dv_out_mv": dv_out * 1e3,
      "err_dv_stat_mv": err_dv_stat * 1e3,
      "err_dv_sys_mv": err_dv_sys * 1e3,
      "err_dv_tot_mv": err_dv_tot * 1e3,
      "dv_in_mv": dv_in * 1e3,
      "tr_10_90_ns": tr_10_90 * 1e9,
      "f_high_mhz": f_high / 1e6,
      "v_base_fit_mv": v_base_fit * 1e3,
      "err_vbase_mv": err_vbase * 1e3,
      "amp_fit_mv": amp_fit * 1e3,
      "err_amp_mv": err_amp * 1e3,
      "tau_f_us": tau_f * 1e6,
      "err_tau_us": err_tau * 1e6,
      "f_pole_khz": f_pole / 1e3,
      "err_f_pole_khz": err_f_pole / 1e3,
      "chi2_val": chi2_val,
      "dof": dof,
      "chi2_red": chi2_red,
      "p_val": p_val,
      "rms_mv": rms_mv,
      "t_plot": t_plot,
      "v_plot": v_plot,
      "t_fit": t_fit,
      "v_fit": v_fit,
      "v_model": v_model,
      "res_mv": res * 1e3,
      "err_x_us": err_x_arr * 1e6,
      "err_y_mv": err_y_arr * 1e3,
      "sigma_tot_mv": sigma_tot * 1e3,
  }


def main() -> None:
  plot_typo.setup_academic_style(**DEFAULT_STYLE_KW)
  plt.rcParams["axes.linewidth"] = 1.5

  script_dir = Path(__file__).resolve().parent
  sim_root = DEFAULT_BASE_DIR / "ANALISI_DATI/SIMULAZIONI"
  out_img_dir = DEFAULT_BASE_DIR / "PRESENTAZIONE/IMMAGINI"
  out_img_dir.mkdir(parents=True, exist_ok=True)

  # --- Parametri configurabili ---
  run_minos = True
  verbose_fit = True
  gain_rel_err_vout = 0.032

  # Finestra di fit in secondi (il grafico include anche salita + pre-trigger):
  fit_start_s: float | None = None
  fit_end_s: float | None = None

  sync_csv = (
      sim_root / "sim_preamplificatore/waveforms_synced/impulso_T5us_sync.csv"
  )
  if not sync_csv.exists():
    raise FileNotFoundError(
        f"File sincronizzato non trovato: {sync_csv}\n"
        "Esegui prima sync_preamplificatore.py per generarlo."
    )

  print(f"File waveform preamplificatore : {sync_csv}")
  print(f"Cartella script                : {script_dir}")

  exp_dir = (
      DEFAULT_BASE_DIR
      / "MISURE_UTILI_CATENA/PREAMPLIFICATORE/preamplificatore_curva_scarica_T5us_200Hz_medie"
  )
  print(f"Exp dir: {exp_dir}")
  n_avg_exp = get_num_avg(exp_dir)

  sigma_ch2 = get_voltage_digit_errors(
      dir_waveform=exp_dir, n_avg=n_avg_exp, ch="CH2"
  )

  print(f"Sigma ch2 : {sigma_ch2}")
  scales = carica_scale_oscilloscopio(exp_dir)
  xincr_s, sigma_t = get_time_digit_errors(dir_metadata=exp_dir, channel="CH2")

  sigma_y_exp = float(sigma_ch2)
  sigma_x_exp = float(sigma_t)
  noise_desc = (
      f"digit+rumore ({exp_dir.name}): sigma_y={sigma_y_exp*1e3:.4f} mV, "
      f"sigma_x={sigma_x_exp*1e9:.2f} ns (xincr={xincr_s*1e9:.1f} ns)"
  )

  comp = get_component_params("preamplificatore")
  r_f_nom = float(comp.get("Rf", comp.get("Rpre", float("nan"))))
  c_pre_nom = float(comp.get("Cpre", comp.get("Cf", 180.0e-12)))

  tau_nom_us = (
      r_f_nom * c_pre_nom * 1e6
      if np.isfinite(r_f_nom) and np.isfinite(c_pre_nom)
      else float("nan")
  )
  f_pole_nom_khz = (
      1.0 / (2.0 * np.pi * r_f_nom * c_pre_nom) / 1e3
      if np.isfinite(tau_nom_us) and tau_nom_us > 0.0
      else float("nan")
  )

  df = pd.read_csv(sync_csv)

  results: list[dict[str, object]] = []
  if "CH2_exp_V" in df.columns:
    t_exp_ch, v_out_exp = extract_waveform(df, channel="CH2_exp")
    try:
      _, v_in_exp = extract_waveform(df, channel="CH1_exp")
    except KeyError:
      v_in_exp = None
    results.append(
        analyze_trace(
            t=t_exp_ch,
            v_out=v_out_exp,
            v_in=v_in_exp,
            c_pre_nom=c_pre_nom,
            r_f_nom=r_f_nom,
            label=r"$V_\mathrm{out}$ Exp.",
            sigma_y_override=sigma_y_exp,
            sigma_x_override=sigma_x_exp,
            sigma_source=noise_desc,
            tail_guard_s=2.5e-6,
            fit_start_s=fit_start_s,
            fit_end_s=fit_end_s,
            gain_rel_err=gain_rel_err_vout,
            vscale_vout=scales["CH2"],
            run_minos=run_minos,
            verbose_fit=verbose_fit,
        )
    )

  if "CH2_sim_V" in df.columns:
    t_sim_ch, v_out_sim = extract_waveform(df, channel="CH2_sim")
    try:
      _, v_in_sim = extract_waveform(df, channel="CH1_sim")
    except KeyError:
      v_in_sim = None
    results.append(
        analyze_trace(
            t=t_sim_ch,
            v_out=v_out_sim,
            v_in=v_in_sim,
            c_pre_nom=c_pre_nom,
            r_f_nom=r_f_nom,
            label="Simulazione LTspice",
            sigma_y_override=None,
            sigma_x_override=0.0,
            sigma_source="fallback minimo (sim)",
            min_sigma_fallback=1e-4,
            tail_guard_s=2.5e-6,
            fit_start_s=fit_start_s,
            fit_end_s=fit_end_s,
            gain_rel_err=0.0,
            run_minos=run_minos,
            verbose_fit=verbose_fit,
        )
    )

  print("\n" + "=" * 82)
  print("ESTRAZIONE PARAMETRI PREAMPLIFICATORE DI CARICA (FIT ODR / IMINUIT)")
  print(f"Stima errori reali     : {noise_desc}")
  print(f"Scala CH2 (se disp.)   : {scales['CH2']} V/div")
  if np.isfinite(tau_nom_us):
    print(
        f"Riferimento nominale   : Rf={r_f_nom*1e-3:.2f} kOhm, Cpre={c_pre_nom*1e12:.2f} pF "
        f"-> tau_nom={tau_nom_us:.3f} us (f_p,nom={f_pole_nom_khz:.4f} kHz)"
    )
  print("-" * 82)
  for r in results:
    print(f"[{r['label']}] - Minimizzatore: {r['optimizer']}")
    print(
        f"  Baseline pre-trig    : {r['v_base_mv']:+.2f} mV (std pre-trig = {r['sigma_base_mv']:.2f} mV)"
    )
    print(
        f"  Errori fit ODR       : sigma_y = {r['sigma_y_fit_mv']:.4f} mV, "
        f"sigma_x = {r['sigma_x_fit_ns']:.2f} ns ({r['sigma_used_desc']})"
    )
    print(
        f"  Picco impulso        : dV_out = {r['dv_out_mv']:.2f} +/- {r['err_dv_stat_mv']:.2f} (stat) "
        f"+/- {r['err_dv_sys_mv']:.2f} (sys) -> +/- {r['err_dv_tot_mv']:.2f} mV (tot) "
        f"@ t = {r['t_peak_us']:.2f} us (dV_in = {r['dv_in_mv']:.1f} mV)"
    )
    print(
        f"  Salita 10%-90%       : t_r = {r['tr_10_90_ns']:.1f} ns -> polo alto f_H ~ {r['f_high_mhz']:.2f} MHz"
    )
    print(
        f"  Costante di scarica  : tau_f = {r['tau_f_us']:.3f} +/- {r['err_tau_us']:.3f} us"
    )
    print(
        f"  Polo dominante       : f_p   = {r['f_pole_khz']:.4f} +/- {r['err_f_pole_khz']:.4f} kHz"
    )
    print(
        f"  Qualita fit coda     : RMS = {r['rms_mv']:.3f} mV | chi2 = {r['chi2_val']:.1f} "
        f"(dof={r['dof']}) -> chi2_rid = {r['chi2_red']:.2f} (p={r['p_val']:.3f})"
    )
    print("-" * 82)
  print("=" * 82)

  fig = plt.figure(figsize=DEFAULT_FIG_SIZE)
  gs = fig.add_gridspec(2, 1, height_ratios=[2.4, 1.0], hspace=0.0)
  ax_main = fig.add_subplot(gs[0])
  ax_res = fig.add_subplot(gs[1], sharex=ax_main)

  data_colors = {
      r"$V_\mathrm{out}$ Exp.": COLOR_VOUT_EXP,
      "Simulazione LTspice": COLOR_VOUT_SIM,
  }
  fit_colors = {
      r"$V_\mathrm{out}$ Exp.": COLOR_FIT_1,
      "Simulazione LTspice": COLOR_FIT_2,
  }

  for r in results:
    lbl = str(r["label"])
    col = data_colors.get(lbl, COLOR_VOUT_EXP)
    fcol = fit_colors.get(lbl, COLOR_FIT_1)
    t_plot_us = np.asarray(r["t_plot"], dtype=float) * 1e6
    v_plot_mv = np.asarray(r["v_plot"], dtype=float) * 1e3
    t_us = np.asarray(r["t_fit"], dtype=float) * 1e6
    vm_mv = np.asarray(r["v_model"], dtype=float) * 1e3
    res_mv = np.asarray(r["res_mv"], dtype=float)
    sigma_tot_mv = np.asarray(r["sigma_tot_mv"], dtype=float)

    err_x_plot = (
        np.full_like(t_plot_us, float(r["sigma_x_fit_ns"]) * 1e-3)
        if float(r["sigma_x_fit_ns"]) > 0.0
        else None
    )
    err_y_plot = np.full_like(v_plot_mv, float(r["sigma_y_fit_mv"]))

    ax_main.errorbar(
        t_plot_us,
        v_plot_mv,
        xerr=err_x_plot,
        yerr=err_y_plot,
        fmt=".",
        ms=2.2,
        elinewidth=0.6,
        capsize=0,
        color=col,
        label=rf"{lbl}",
    )
    ax_main.plot(
        t_us,
        vm_mv,
        "-",
        lw=2.0,
        color=fcol,
        label=(
            rf"Fit {lbl}: $\tau_f = {r['tau_f_us']:.2f}\,\mu\mathrm{{s}}$ "
            rf"($f_p = {r['f_pole_khz']:.2f}\,\mathrm{{kHz}}$)"
        ),
    )
    ax_res.errorbar(
        t_us,
        res_mv,
        yerr=sigma_tot_mv,
        fmt=".",
        ms=2.0,
        elinewidth=0.6,
        capsize=0,
        color=fcol,
        label=lbl,
    )

  if results:
    ax_main.set_xlim(
        min(float(r["plot_start_us"]) for r in results),
        max(float(r["fit_stop_us"]) for r in results),
    )

  ax_main.set_ylabel(
      r"$V_{\mathrm{out}}$ [mV]", fontsize=DEFAULT_STYLE_KW["labelsize"]
  )
  _style_axis(ax_main)
  leg_main = ax_main.legend(
      loc="upper right",
      fontsize=DEFAULT_STYLE_KW["legendsize"],
      frameon=True,
      fancybox=False,
      facecolor="white",
      edgecolor="black",
      framealpha=1.0,
      markerscale=DEFAULT_LEGEND_MARKERSIZE,
  )
  _set_legend_round_markers(leg_main, markerscale=DEFAULT_LEGEND_MARKERSIZE)
  plt.setp(ax_main.get_xticklabels(), visible=False)

  ax_res.set_ylim(-10, 10)
  ax_res.axhline(0.0, color="#111111", lw=1.0, ls="--")
  ax_res.set_xlabel(
      r"Tempo $t$ [$\mu$s]", fontsize=DEFAULT_STYLE_KW["labelsize"]
  )
  ax_res.set_ylabel(
      r"Residui [mV]", fontsize=DEFAULT_STYLE_KW["labelsize"]
  )
  _style_axis(ax_res)
  leg_res = ax_res.legend(
      loc="upper left",
      fontsize=DEFAULT_STYLE_KW["legendsize"],
      frameon=True,
      fancybox=False,
      facecolor="white",
      edgecolor="black",
      framealpha=1.0,
      markerscale=DEFAULT_LEGEND_MARKERSIZE,
  )
  _set_legend_round_markers(leg_res, markerscale=DEFAULT_LEGEND_MARKERSIZE)

  out_pdf = out_img_dir / "preamp_fit_tau_polo.png"
  fig.tight_layout(pad=0.25)
  fig.savefig(
      out_pdf,
      format="png",
      bbox_inches="tight",
      pad_inches=0.05,
      dpi=300,
  )
  print(f"[OK] Grafico fit salvato in: {out_pdf}")
  plt.show()


if __name__ == "__main__":
  main()