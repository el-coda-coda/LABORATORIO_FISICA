from __future__ import annotations

import math
from pathlib import Path
import LabPhysicsTools as lpt
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from componenti_catena import get_component_params
from waveform_sync_plot import (
    DEFAULT_BASE_DIR,
    DEFAULT_FIG_SIZE,
    DEFAULT_STYLE_KW,
    DEFAULT_TICKS_KW,
    run_ltspice_circuit,
)

try:
  from impostazioni_colori import (
      COLOR_FIT_1,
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

# ================= CONFIGURAZIONE PREAMPLIFICATORE =================
SCRIPT_DIR = Path(__file__).resolve().parent
SIM_ROOT = DEFAULT_BASE_DIR / "ANALISI_DATI/SIMULAZIONI"
OUT_IMG_DIR = DEFAULT_BASE_DIR / "PRESENTAZIONE/IMMAGINI"

RUN_LTSIM = True
V_PULSE_AMP_SIM = -1.02       # [V] ampiezza impulso VG nella simulazione
SUBTRACT_SIM_BASELINE = True  # sottrae la baseline pre-impulso anche su CH2 simulato
T_MAX_FIT_US = 11.5           # Soglia temporale per includere/escludere punti (se presente T_us)
M_P0 = 5.23e-3                # [V/pC] stima iniziale pendenza
X_MAX = 185.0                 # [pC]
Y_MIN = -0.05                 # [V]
Y_MAX = 1.05                  # [V]
err_rel_RIN = 27.0/(67.0e3)

# ===================================================================

# Tabella "Linearità" dal logbook (foglio: preamplificatore)
# Colonne: Freq Input, T [us], Qin [pC], Vmax_pre [V], V/div [mV]
DF_LINEARITA = pd.DataFrame({
    "freq_input_str": [
        "500 Hz", "500 Hz", "500 Hz",
        "200 Hz", "200 Hz", "200 Hz", "200 Hz", "200 Hz", "200 Hz", "200 Hz",
    ],
    "T_us": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
    "Qin_pC": [
        30.337730, 45.506595, 60.675461,
        75.844326, 91.013191, 106.182056, 121.350921, 136.519786, 151.688652, 166.857517,
    ],
    "Vmax_pre_V": [0.166, 0.244, 0.327, 0.407, 0.485, 0.563, 0.640, 0.725, 0.798, 0.875],
    "Vdiv_mV": [25.2, 35.6, 48.8, 61.0, 71.0, 81.0, 91.0, 106.0, 116.0, 128.0],
})

# ================= STILE E DIMENSIONI =================
HLINE_WIDTH = 1.6
# ======================================================


def fmt_val_err_1sig(val: float, err: float, unit: str = "") -> str:
  """Formatta (val ± err) arrotondando l'errore a 1 cifra significativa."""
  if not (np.isfinite(val) and np.isfinite(err)) or err <= 0:
    core = f"{val:.4g}"
  else:
    exp_err = int(math.floor(math.log10(abs(err))))
    dec_place = exp_err
    err_r = round(err, -dec_place)
    val_r = round(val, -dec_place)
    exp_err = int(math.floor(math.log10(abs(err_r))))
    n_dec = max(0, -exp_err)
    core = f"{val_r:.{n_dec}f} \\pm {err_r:.{n_dec}f}"
  return rf"${core}\,\mathrm{{{unit}}}$" if unit else rf"${core}$"


def style_axis(ax: plt.Axes) -> None:
  """Applica tacche, griglia, dimensioni tick e spessore bordi da DEFAULT_TICKS_KW/DEFAULT_STYLE_KW."""
  lpt.plot_typo.apply_academic_ticks_and_grid(
      ax, scale_x="linear", scale_y="linear", **DEFAULT_TICKS_KW
  )
  ax.tick_params(
      axis="both", which="major", labelsize=DEFAULT_STYLE_KW["ticksize"]
  )
  for spine in ax.spines.values():
    spine.set_linewidth(1.5)


def make_legend(
    ax: plt.Axes,
    loc: str = "upper left",
    ncol: int = 1,
    fontsize: float | None = None,
) -> None:
  """Crea la legenda con cornice squadrata coerente con DEFAULT_STYLE_KW."""
  leg_fs = DEFAULT_STYLE_KW["legendsize"] if fontsize is None else fontsize
  leg = ax.legend(
      loc=loc,
      fontsize=leg_fs,
      frameon=True,
      fancybox=False,
      facecolor="white",
      edgecolor="black",
      framealpha=1.0,
      borderpad=0.35,
      handlelength=1.5,
      ncol=ncol,
      markerscale=1,
  )
  leg.get_frame().set_linewidth(1.2)
  handles = getattr(leg, "legend_handles", getattr(leg, "legendHandles", []))
  for h in handles:
    if hasattr(h, "set_markersize"):
      cur_ms = h.get_markersize()
      if cur_ms and cur_ms > 0:
        h.set_markersize(6.0)
    if hasattr(h, "set_alpha"):
      h.set_alpha(1.0)


def simula_picchi_preamp_ltspice(
    df_lin: pd.DataFrame,
    sim_root: Path,
    script_dir: Path,
    v_pulse_amp: float = V_PULSE_AMP_SIM,
    subtract_baseline: bool = SUBTRACT_SIM_BASELINE,
) -> np.ndarray:
  """Esegue preamplificatore.asc per ciascun punto della tabella di linearità."""
  t_delay = 20.0e-6
  t_rise = 5.0e-9
  t_period = 5.0e-3
  t_stop = 800.0e-6
  dt_max = 50.0e-9

  sources_base = {
      "V+": 14.999,
      "V-": -15.005,
  }
  circuit_params = get_component_params("preamplificatore")

  asc_candidates = [
      sim_root / "preamplificatore.asc",
      script_dir / "preamplificatore.asc",
      DEFAULT_BASE_DIR / "preamplificatore.asc",
  ]

  v_sim_peaks = np.full(len(df_lin), np.nan, dtype=float)

  for idx, row in df_lin.iterrows():
    t_pulse = float(row["T_us"]) * 1e-6
    sources_run = {
        "VG": (
            f"PULSE(0 {v_pulse_amp:g} {t_delay:g} {t_rise:g} {t_rise:g} "
            f"{t_pulse:g} {t_period:g})"
        ),
        **sources_base,
    }
    directives = (
        f"\nTEXT -336 220 Left 2 !.options plotwinsize=0\n"
        f"TEXT -336 250 Left 2 !.save V(CH1) V(CH2)\n"
        f"TEXT -336 280 Left 2 !.tran 0 {t_stop:.6e} 0 {dt_max:.6e}\n"
        f"TEXT -336 310 Left 2 !.meas TRAN vout_base AVG V(CH2) FROM 0 TO {0.8*t_delay:.6e}\n"
        f"TEXT -336 340 Left 2 !.meas TRAN vout_max MAX V(CH2) FROM {t_delay:.6e} TO {t_stop:.6e}\n"
        f"TEXT -336 370 Left 2 !.meas TRAN t_peak FIND time WHEN V(CH2)=vout_max\n"
        f"TEXT -336 400 Left 2 !.meas TRAN vout_amp PARAM vout_max-vout_base\n"
    )
    run_name = f"impulso_T{t_pulse*1e6:g}us"
    wave_csv = (
        sim_root / "sim_preamplificatore/waveforms" / f"{run_name}_waveform.csv"
    )
    run_ltspice_circuit(
        asc_candidates=asc_candidates,
        run_name=run_name,
        sources=sources_run,
        circuit_params=circuit_params,
        directives=directives,
        work_dir=script_dir / "sim_batch_preamp",
        wave_csv=wave_csv,
    )
    if wave_csv.exists():
      df_w = pd.read_csv(wave_csv)
      time_col = next(
          (c for c in df_w.columns if c.lower() in ("time_s", "time", "t")),
          None,
      )
      ch2_col = next(
          (
              c
              for c in df_w.columns
              if "ch2" in c.lower() or "vout" in c.lower()
          ),
          None,
      )
      if ch2_col is not None:
        v_ch2 = df_w[ch2_col].to_numpy(dtype=float)
        v_peak = float(np.max(v_ch2))
        if subtract_baseline and time_col is not None:
          t_w = df_w[time_col].to_numpy(dtype=float)
          pre_mask = (t_w >= 0.0) & (t_w <= 0.8 * t_delay)
          if np.any(pre_mask):
            v_peak -= float(np.mean(v_ch2[pre_mask]))
        v_sim_peaks[idx] = v_peak

  return v_sim_peaks


def add_fit_summary_box(
    ax: plt.Axes,
    lines: list[str],
    loc: str = "upper right",
) -> plt.Text:
  """Aggiunge un box squadrato con i risultati del fit (chi2/dof e parametri)."""
  pos_map = {
      "upper right": (0.98, 0.96, "right", "top"),
      "lower right": (0.98, 0.04, "right", "bottom"),
      "upper left": (0.02, 0.96, "left", "top"),
      "lower left": (0.02, 0.04, "left", "bottom"),
  }
  x_pos, y_pos, ha, va = pos_map.get(loc, (0.98, 0.96, "right", "top"))
  box_text = "\n".join(lines)

  txt = ax.text(
      x_pos,
      y_pos,
      box_text,
      transform=ax.transAxes,
      fontsize=DEFAULT_STYLE_KW["textsize"],
      ha=ha,
      va=va,
      zorder=4,
      bbox=dict(
          boxstyle="square,pad=0.4",
          facecolor="white",
          edgecolor="black",
          linewidth=1.2,
          alpha=1.0,
      ),
  )
  return txt


def main() -> None:
  lpt.plot_typo.setup_academic_style(**DEFAULT_STYLE_KW)
  plt.rcParams["axes.linewidth"] = 1.5

  df = DF_LINEARITA.copy()
  x_all = df["Qin_pC"].to_numpy(dtype=float)
  y_all = df["Vmax_pre_V"].to_numpy(dtype=float)
  vdiv_all = df["Vdiv_mV"].to_numpy(dtype=float) * 1e-3  # conversione mV -> V

  # Incertezza casuale da lettura su scala V/div (rettangolare -> /sqrt(3))
  err_y_all = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_all
  err_x_all = x_all * err_rel_RIN

  if "T_us" in df.columns:
    mask_fit = df["T_us"].to_numpy(dtype=float) <= T_MAX_FIT_US
  else:
    mask_fit = np.ones(len(x_all), dtype=bool)
  mask_excl = ~mask_fit

  x_fit, y_fit, ey_fit = x_all[mask_fit], y_all[mask_fit], err_y_all[mask_fit]
  x_excl, y_excl, ey_excl, ex_excl = x_all[mask_excl], y_all[mask_excl], err_y_all[mask_excl], err_x_all[mask_excl]
  err_x_fit = err_x_all[mask_fit]

  def retta_linearita_preamp(
      q_in: np.ndarray, m: float, q: float
  ) -> np.ndarray:
    return m * q_in + q

  pip_lin = lpt.FitPipeline(
      model=retta_linearita_preamp,
      param_names=["m", "q"],
      p0=[M_P0, 0.0],
      run_minos=True,
      verbose=True,
  )
  res_lin = pip_lin.fit(
      x_fit, y_fit, err_x=err_x_fit, err_y=ey_fit, odr_lin_Newton=True
  )

  m_fit = float(res_lin["m"].valore)
  m_err = float(res_lin["m"].err_hesse)
  q_fit = float(res_lin["q"].valore)
  q_err = float(res_lin["q"].err_hesse)

  c_eff_pf = 1.0 / m_fit
  c_eff_err_pf = m_err / (m_fit**2)

  v_sim_all = None
  if RUN_LTSIM:
    try:
      v_sim_all = simula_picchi_preamp_ltspice(df, SIM_ROOT, SCRIPT_DIR)
    except Exception as exc:
      print(f"[AVVISO] Simulazione LTspice linearità non eseguita: {exc}")

  has_valid_sim = v_sim_all is not None and np.all(np.isfinite(v_sim_all))

  fig = plt.figure(figsize=DEFAULT_FIG_SIZE)
  gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
  gs.update(hspace=0.0)

  ax_main = fig.add_subplot(gs[0, 0])
  ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

  x_dense = np.linspace(0.0, X_MAX, 400)
  ax_main.plot(
      x_dense,
      retta_linearita_preamp(x_dense, *res_lin.valori()),
      color=COLOR_FIT_1,
      lw=1.8,
      label=r"Fit lineare",
      zorder=2,
  )

  if has_valid_sim:
    ax_main.plot(
        x_all,
        v_sim_all,
        color=COLOR_VOUT_SIM,
        ls="--",
        lw=1.8,
        label=r"Simulazione LTspice",
        zorder=2,
    )

  ax_main.errorbar(
      x_fit,
      y_fit,
      yerr=ey_fit,
      xerr=err_x_fit,
      fmt="o",
      markersize=6,
      color=COLOR_VOUT_EXP,
      ecolor=COLOR_VOUT_EXP,
      elinewidth=1.0,
      capsize=3,
      capthick=1.0,
      label=rf"Dati fittati ($N = {len(x_fit)}$)",
      zorder=3,
  )

  if np.any(mask_excl):
    ax_main.errorbar(
        x_excl,
        y_excl,
        yerr=ey_excl,
        xerr=ex_excl,
        fmt="s",
        markersize=6,
        color=COLOR_VIN_EXP,
        ecolor=COLOR_VIN_EXP,
        elinewidth=1.0,
        capsize=3,
        capthick=1.0,
        label=rf"Esclusi dal fit ($N = {len(x_excl)}$)",
        zorder=3,
    )

  # --- Pannello residui: Fit lineare + Simulazione LTspice ---
  ax_res.errorbar(
      x_fit,
      res_lin.residui,
      yerr=res_lin.sigma_tot,
      fmt="o",
      markersize=6,
      color=COLOR_VOUT_EXP,
      ecolor=COLOR_VOUT_EXP,
      elinewidth=1.0,
      capsize=3,
      capthick=1.0,
      label=r"Exp $-$ Fit",
      zorder=3,
  )

  max_dev = float(np.max(np.abs(res_lin.residui) + res_lin.sigma_tot))

  if has_valid_sim:
    res_sim_fit = y_fit - v_sim_all[mask_fit]
    err_sim_fit = np.zeros_like(res_sim_fit)
    err_res_sim = np.hypot(ey_fit, err_sim_fit)
    ax_res.errorbar(
        x_fit,
        res_sim_fit,
        yerr=err_res_sim,
        fmt="o",
        markersize=6,
        color=COLOR_VOUT_SIM,
        ecolor=COLOR_VOUT_SIM,
        elinewidth=1.0,
        capsize=3,
        capthick=1.0,
        label=r"Exp $-$ Sim",
        zorder=3,
    )
    max_dev_sim = float(np.max(np.abs(res_sim_fit) + err_res_sim))
    max_dev = max(max_dev, max_dev_sim)

  ax_res.axhline(0.0, color=COLOR_VIN_SIM, ls="--", lw=HLINE_WIDTH, zorder=2)

  style_axis(ax_main)
  style_axis(ax_res)
  ax_main.tick_params(axis="x", labelbottom=False)

  ax_main.set_xlim(0.0, X_MAX)
  ax_main.set_ylim(Y_MIN, Y_MAX)
  ax_main.yaxis.set_major_locator(ticker.MultipleLocator(0.2))

  ax_res.set_ylim(-1.25 * max_dev, 1.25 * max_dev)
  ax_res.yaxis.set_major_locator(
      ticker.MaxNLocator(nbins=3, symmetric=True, prune="both")
  )

  ax_main.set_ylabel(
      r"$V_{\mathrm{max,pre}}$ $[\mathrm{V}]$",
      fontsize=DEFAULT_STYLE_KW["labelsize"],
  )
  ax_res.set_ylabel(
      r"Residui $[\mathrm{V}]$",
      fontsize=DEFAULT_STYLE_KW["labelsize"],
  )
  ax_res.set_xlabel(
      r"$Q_{\mathrm{in}}$ $[\mathrm{pC}]$",
      fontsize=DEFAULT_STYLE_KW["labelsize"],
  )

  make_legend(ax_main, loc="upper left", ncol=1)
  make_legend(ax_res, loc="upper left", ncol=2)

  chi2_val = float(res_lin.chi2)
  dof_val = int(res_lin.dof)
  chi2_red = float(res_lin.chi2_rid)

  summary_lines = [
      rf"$\chi^2/\mathrm{{dof}} = {chi2_val:.1f}/{dof_val} = {chi2_red:.2f}$",
      rf"$m = \left({fmt_val_err_1sig(m_fit, m_err).strip('$')}\right)\,\mathrm{{V/pC}}$",
      rf"$q = \left({fmt_val_err_1sig(q_fit, q_err).strip('$')}\right)\,\mathrm{{V}}$",
      rf"$C_{{\mathrm{{eff}}}} = \left({fmt_val_err_1sig(c_eff_pf, c_eff_err_pf).strip('$')}\right)\,\mathrm{{pF}}$",
  ]
  add_fit_summary_box(ax_main, summary_lines, loc="lower right")

  print("\n=== FIT LINEARITÀ PREAMPLIFICATORE ===")
  print(f"m     = {m_fit:.6e} +/- {m_err:.6e} V/pC")
  print(f"q     = {q_fit:.6f} +/- {q_err:.6f} V")
  print(f"C_eff = {c_eff_pf:.2f} +/- {c_eff_err_pf:.2f} pF")
  print(f"chi2/dof = {res_lin.chi2_rid:.3f}")

  OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
  out_png = OUT_IMG_DIR / "linearita_preamplificatore_fit_residui.png"

  fig.tight_layout(pad=0.25)
  fig.savefig(
      out_png,
      format="png",
      bbox_inches="tight",
      pad_inches=0.05,
      dpi=300,
  )
  plt.show()


if __name__ == "__main__":
  main()