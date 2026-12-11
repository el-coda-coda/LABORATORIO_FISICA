from __future__ import annotations

import math
from pathlib import Path
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from LabPhysicsTools import FitPipeline, plot_typo
from componenti_catena import get_component_params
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
      COLOR_VOUT_EXP,
      COLOR_VOUT_SIM,
  )
except ImportError:
  COLOR_VOUT_EXP = "tab:blue"
  COLOR_VOUT_SIM = "#2ca02c"
  COLOR_VIN_EXP = "tab:red"
  COLOR_FIT_1 = "#ff7f0e"
  COLOR_FIT_2 = "#9467bd"

# ================= CONFIGURAZIONE SHAPER (NON COMPENSATO) =================
SCRIPT_DIR = Path(__file__).resolve().parent
SIM_ROOT = DEFAULT_BASE_DIR / "ANALISI_DATI/SIMULAZIONI"
OUT_DIR = DEFAULT_BASE_DIR / "PRESENTAZIONE/IMMAGINI"

SIM_SHAPER_CSV = (
    SIM_ROOT
    / "sim_shaper_freq"
    / "risultati_sim_shaper_freq.csv"
)

RUN_LTSIM_AC = True
INCLUDE_EXTRA_FREQ_POINTS = False  # False -> usa i punti ordinati da 0.05 a 2000 kHz
GMAX_P0 = 0.48
GMAX_LIM = (0.01, 5.0)
LINE_WIDTH = 1.8
# ==========================================================================

# Tabella "risposta in frequenza" dal logbook (foglio: formatore)
# Colonne: frequenza [kHz], Vpp IN [V], V/div (IN), Vpp OUT [V], V/div (OUT), A[dB]
DF_BODE_SHAPER = pd.DataFrame({
    "freq_khz": [
        0.05, 0.20, 1.00, 3.00, 7.00, 12.90, 22.00, 50.00,
        100.00, 250.00, 500.00, 1000.00, 2000.00,
        10.00, 15.00, 12.909,
    ],
    "vin_pp_exp": [
        1.02, 1.02, 1.02, 1.02, 1.02, 1.02, 1.02, 1.02,
        1.03, 1.03, 1.05, 1.05, 1.05,
        1.02, 1.02, 1.02,
    ],
    "vdiv_in_V": [
        0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
        0.20, 0.20, 0.20, 0.20, 0.20,
        0.20, 0.20, 0.20,
    ],
    "vpp_out_exp": [
        0.0056, 0.0160, 0.0792, 0.2240, 0.4120, 0.4800, 0.4060, 0.2240,
        0.1190, 0.0488, 0.0264, 0.0144, 0.0096,
        0.4680, 0.4700, 0.4780,
    ],
    "vdiv_out_V": [
        0.020, 0.020, 0.020, 0.050, 0.057, 0.066, 0.066, 0.0328,
        0.020, 0.020, 0.020, 0.020, 0.020,
        0.065, 0.065, 0.065,
    ],
    "is_extra": [False] * 13 + [True, True, True],
})


def fmt_val_err_1sig(val: float, err: float, unit: str = "") -> str:
  """Formatta (val ± err) arrotondando l'errore a 1 cifra significativa."""
  if not (np.isfinite(val) and np.isfinite(err)) or err <= 0:
    core = f"{val:.2f}"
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
  plot_typo.apply_academic_ticks_and_grid(
      ax, scale_x="log", scale_y="linear", **DEFAULT_TICKS_KW
  )
  ax.tick_params(
      axis="both", which="major", labelsize=DEFAULT_STYLE_KW["ticksize"]
  )
  for spine in ax.spines.values():
    spine.set_linewidth(1.5)


def make_legend(
    ax: plt.Axes,
    loc: str = "lower left",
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


def add_fit_summary_box(
    ax: plt.Axes,
    lines: list[str],
    loc: str = "lower right",
) -> None:
  """Aggiunge un box squadrato con i risultati del fit (chi2/dof e parametri)."""
  pos_map = {
      "upper right": (0.98, 0.96, "right", "top"),
      "lower right": (0.98, 0.04, "right", "bottom"),
      "upper left": (0.02, 0.96, "left", "top"),
      "lower left": (0.02, 0.04, "left", "bottom"),
  }
  x_pos, y_pos, ha, va = pos_map.get(loc, (0.98, 0.04, "right", "bottom"))
  ax.text(
      x_pos,
      y_pos,
      "\n".join(lines),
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


def carica_sim_shaper_da_csv(
    csv_path: Path,
    include_extra: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
  """Carica frequenza [Hz] e guadagno simulato [dB] dal CSV dello shaper."""
  if not csv_path.exists():
    return None, None

  df_sim = pd.read_csv(csv_path)
  if not include_extra and "is_extra" in df_sim.columns:
    df_sim = df_sim[~df_sim["is_extra"].astype(bool)].copy()

  if "freq_hz" in df_sim.columns:
    f_sim = df_sim["freq_hz"].to_numpy(dtype=float)
  elif "freq_khz" in df_sim.columns:
    f_sim = df_sim["freq_khz"].to_numpy(dtype=float) * 1e3
  else:
    return None, None

  if "a_db_sim" in df_sim.columns:
    g_db_sim = df_sim["a_db_sim"].to_numpy(dtype=float)
  elif {"v2_pp_sim", "v1_pp_sim"}.issubset(df_sim.columns):
    v1 = df_sim["v1_pp_sim"].to_numpy(dtype=float)
    v2 = df_sim["v2_pp_sim"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
      g_db_sim = 20.0 * np.log10(v2 / v1)
  else:
    return None, None

  return f_sim, g_db_sim


def main() -> None:
  plot_typo.setup_academic_style(**DEFAULT_STYLE_KW)
  plt.rcParams["axes.linewidth"] = 1.5
  _ = get_component_params("shaper")

  df_raw = DF_BODE_SHAPER.copy()
  if not INCLUDE_EXTRA_FREQ_POINTS:
    df_raw = df_raw[~df_raw["is_extra"]].copy()

  order = np.argsort(df_raw["freq_khz"].to_numpy(dtype=float))
  df = df_raw.iloc[order].reset_index(drop=True)

  freq_all = df["freq_khz"].to_numpy(dtype=float) * 1e3
  vin_all = df["vin_pp_exp"].to_numpy(dtype=float)
  vout_all = df["vpp_out_exp"].to_numpy(dtype=float)
  vdiv_in_all = df["vdiv_in_V"].to_numpy(dtype=float)
  vdiv_out_all = df["vdiv_out_V"].to_numpy(dtype=float)

  H_all = vout_all / vin_all
  y_all = 20.0 * np.log10(H_all)

  err_vin_all = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_in_all
  err_vout_all = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_out_all
  err_H_all = H_all * np.sqrt(
      (err_vin_all / vin_all) ** 2 + (err_vout_all / vout_all) ** 2
  )
  err_y_all = (20.0 / np.log(10.0)) * (err_H_all / H_all)

  mask_valid = np.ones(len(freq_all), dtype=bool)
  mask_excl = ~mask_valid

  x_fit, y_fit, ey_fit = (
      freq_all[mask_valid],
      y_all[mask_valid],
      err_y_all[mask_valid],
  )
  x_excl, y_excl, ey_excl = (
      freq_all[mask_excl],
      y_all[mask_excl],
      err_y_all[mask_excl],
  )

  f_sim: np.ndarray | None = None
  g_db_sim: np.ndarray | None = None
  if RUN_LTSIM_AC:
    try:
      f_sim, g_db_sim = carica_sim_shaper_da_csv(
          SIM_SHAPER_CSV,
          include_extra=INCLUDE_EXTRA_FREQ_POINTS,
      )
    except Exception as exc:
      print(f"[AVVISO] Lettura CSV simulazione shaper non eseguita: {exc}")

  OUT_DIR.mkdir(parents=True, exist_ok=True)

  def crea_grafico_bode_shaper_2poli(
      y_dense_curve,
      g_peak_db: float,
      f_peak_hz: float,
      res_obj,
      fit_label: str,
      summary_lines: list[str],
      output_path: Path,
  ) -> None:
    fig = plt.figure(figsize=DEFAULT_FIG_SIZE)
    gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
    gs.update(hspace=0.0)

    ax_main = fig.add_subplot(gs[0, 0])
    ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

    x_min = 0.6 * float(np.min(freq_all))
    x_max = 1.6 * float(np.max(freq_all))
    x_dense = np.geomspace(x_min, x_max, 600)

    ax_main.plot(
        x_dense,
        y_dense_curve(x_dense),
        color=COLOR_FIT_1,
        lw=LINE_WIDTH,
        label=fit_label,
        zorder=2,
    )

    has_valid_sim = False
    f_sim_sorted = np.array([], dtype=float)
    g_sim_sorted = np.array([], dtype=float)
    if f_sim is not None and g_db_sim is not None:
      valid_sim = np.isfinite(f_sim) & np.isfinite(g_db_sim)
      if np.any(valid_sim):
        order_sim = np.argsort(f_sim[valid_sim])
        f_sim_sorted = f_sim[valid_sim][order_sim]
        g_sim_sorted = g_db_sim[valid_sim][order_sim]
        has_valid_sim = True
        ax_main.plot(
            f_sim_sorted,
            g_sim_sorted,
            color=COLOR_VOUT_SIM,
            ls="--",
            lw=LINE_WIDTH,
            label=r"Simulazione LTspice (\texttt{shaper.asc})",
            zorder=2,
        )

    ax_main.axhline(
        g_peak_db,
        color=COLOR_FIT_2,
        ls=":",
        lw=LINE_WIDTH,
        label=rf"Picco ($\approx {g_peak_db:.2f}\,\mathrm{{dB}}$)",
        zorder=1,
    )
    ax_main.axvline(
        f_peak_hz,
        color=COLOR_VIN_EXP,
        ls="--",
        lw=LINE_WIDTH,
        alpha=0.8,
        label=rf"$f_0 \approx {f_peak_hz / 1e3:.2f}\,\mathrm{{kHz}}$",
        zorder=1,
    )

    ax_main.errorbar(
        x_fit,
        y_fit,
        yerr=ey_fit,
        fmt="o",
        markersize=6,
        color=COLOR_VOUT_EXP,
        ecolor=COLOR_VOUT_EXP,
        elinewidth=1.0,
        capsize=3.0,
        capthick=1.0,
        label=rf"$|H(f)|\, [\mathrm{{dB}}]$ ($N={len(x_fit)}$)",
        zorder=3,
    )

    if np.any(mask_excl):
      ax_main.errorbar(
          x_excl,
          y_excl,
          yerr=ey_excl,
          fmt="s",
          markersize=6,
          color=COLOR_VIN_EXP,
          ecolor=COLOR_VIN_EXP,
          elinewidth=1.0,
          capsize=3.0,
          capthick=1.0,
          label=r"Dati esclusi dal fit",
          zorder=3,
      )

    # --- Pannello residui: Fit 2 poli + Simulazione LTspice ---
    ax_res.errorbar(
        x_fit,
        res_obj.residui,
        yerr=res_obj.sigma_tot,
        fmt="o",
        markersize=6,
        color=COLOR_VOUT_EXP,
        ecolor=COLOR_VOUT_EXP,
        elinewidth=1.0,
        capsize=3.0,
        capthick=1.0,
        label=r"Exp $-$ Fit",
        zorder=3,
    )
    max_dev = float(np.max(np.abs(res_obj.residui) + res_obj.sigma_tot))

    if has_valid_sim and len(f_sim_sorted) >= 2:
      in_sim_range = (x_fit >= f_sim_sorted[0]) & (x_fit <= f_sim_sorted[-1])
      if np.any(in_sim_range):
        g_sim_interp = np.interp(
            np.log10(x_fit[in_sim_range]),
            np.log10(f_sim_sorted),
            g_sim_sorted,
        )
        res_sim_fit = y_fit[in_sim_range] - g_sim_interp
        ax_res.errorbar(
            x_fit[in_sim_range],
            res_sim_fit,
            yerr=ey_fit[in_sim_range],
            fmt="o",
            markersize=6,
            color=COLOR_VOUT_SIM,
            ecolor=COLOR_VOUT_SIM,
            elinewidth=1.0,
            capsize=3.0,
            capthick=1.0,
            label=r"Exp $-$ Sim",
            zorder=3,
        )
        max_dev_sim = float(np.max(np.abs(res_sim_fit) + ey_fit[in_sim_range]))
        max_dev = max(max_dev, max_dev_sim)

    ax_res.axhline(0.0, color=COLOR_FIT_1, ls="--", lw=LINE_WIDTH, zorder=2)

    style_axis(ax_main)
    style_axis(ax_res)
    ax_main.tick_params(axis="x", labelbottom=False)

    ax_main.set_xlim(x_min, x_max)
    y_min = np.floor(np.min(y_all) - 5.0)
    y_max = np.ceil(np.max(y_all) + 6.0)
    ax_main.set_ylim(y_min, y_max)
    ax_main.yaxis.set_major_locator(ticker.MultipleLocator(10.0))

    ax_res.set_ylim(-1.25 * max_dev, 1.25 * max_dev)
    ax_res.yaxis.set_major_locator(
        ticker.MaxNLocator(nbins=3, symmetric=True, prune="both")
    )

    ax_main.set_ylabel(
        r"$|H(f)|$ $[\mathrm{dB}]$",
        fontsize=DEFAULT_STYLE_KW["labelsize"],
    )
    ax_res.set_ylabel(
        r"Residui $[\mathrm{dB}]$",
        fontsize=DEFAULT_STYLE_KW["labelsize"],
    )
    ax_res.set_xlabel(
        r"Frequenza $f$ $[\mathrm{Hz}]$",
        fontsize=DEFAULT_STYLE_KW["labelsize"],
    )

    make_legend(ax_main, loc="upper left", ncol=1)
    make_legend(ax_res, loc="lower left", ncol=2)
    add_fit_summary_box(ax_main, summary_lines, loc="upper right")

    fig.tight_layout(pad=0.25)
    fig.savefig(
        output_path,
        format="png",
        bbox_inches="tight",
        pad_inches=0.05,
        dpi=300,
    )

  # ==========================================================================
  # MODELLO 1: 2 POLI (PASSA-ALTO f_1, PASSA-BASSO f_2) -> (G_max, f_1, f_2)
  # ==========================================================================
  def modello_shaper_2poli_f1_f2(
      f: np.ndarray, g_max: float, f_1: float, f_2: float
  ) -> np.ndarray:
    f1_safe = np.maximum(np.asarray(f_1, dtype=float), 1e-3)
    f2_safe = np.maximum(np.asarray(f_2, dtype=float), 1e-3)
    gmax_safe = np.maximum(np.asarray(g_max, dtype=float), 1e-300)
    r_safe = np.maximum(f2_safe / f1_safe, 1e-6)
    ratio_safe = np.maximum((1.0 + r_safe) / r_safe, 1e-300)

    norm_db = 20.0 * np.log10(ratio_safe)
    hp_db = 10.0 * np.log10(((f / f1_safe) ** 2) / (1.0 + (f / f1_safe) ** 2))
    lp_db = -10.0 * np.log10(1.0 + (f / f2_safe) ** 2)
    return 20.0 * np.log10(gmax_safe) + norm_db + hp_db + lp_db

  pip_f1f2 = FitPipeline(
      model=modello_shaper_2poli_f1_f2,
      param_names=["G_max", "f_1", "f_2"],
      p0=[GMAX_P0, 12.9e3, 12.9e3],
      limits={"G_max": GMAX_LIM, "f_1": (500.0, 200e3), "f_2": (500.0, 500e3)},
      run_minos=True,
      verbose=True,
  )
  res_f1f2 = pip_f1f2.fit(x_fit, y_fit, err_y=ey_fit)

  gmax_1 = float(res_f1f2["G_max"].valore)
  gmax_1_err = float(res_f1f2["G_max"].err_hesse)
  f1_1 = float(res_f1f2["f_1"].valore)
  f1_1_err = float(res_f1f2["f_1"].err_hesse)
  f2_1 = float(res_f1f2["f_2"].valore)
  f2_1_err = float(res_f1f2["f_2"].err_hesse)
  f0_1 = float(np.sqrt(f1_1 * f2_1))
  g_peak_1_db = float(20.0 * np.log10(gmax_1))

  crea_grafico_bode_shaper_2poli(
      y_dense_curve=lambda x: modello_shaper_2poli_f1_f2(x, gmax_1, f1_1, f2_1),
      g_peak_db=g_peak_1_db,
      f_peak_hz=f0_1,
      res_obj=res_f1f2,
      fit_label=r"Fit shaper 2 poli ($f_1, f_2$)",
      summary_lines=[
          rf"$\chi^2/\mathrm{{dof}} = {float(res_f1f2.chi2):.1f}/{int(res_f1f2.dof)} = {float(res_f1f2.chi2_rid):.2f}$",
          rf"$G_{{\max}} = {fmt_val_err_1sig(gmax_1, gmax_1_err).strip('$')}$",
          rf"$f_1 = \left({fmt_val_err_1sig(f1_1 / 1e3, f1_1_err / 1e3).strip('$')}\right)\,\mathrm{{kHz}}$",
          rf"$f_2 = \left({fmt_val_err_1sig(f2_1 / 1e3, f2_1_err / 1e3).strip('$')}\right)\,\mathrm{{kHz}}$",
      ],
      output_path=OUT_DIR / "shaper_bode_2poli_f1_f2_residui.png",
  )

  # ==========================================================================
  # MODELLO 2: RIPARAMETRIZZAZIONE CENTRATA SUL PICCO (G_max, f_0, r = f_2/f_1)
  # ==========================================================================
  def modello_shaper_2poli_picco(
      f: np.ndarray, g_max: float, f_0: float, r: float
  ) -> np.ndarray:
    r_safe = np.maximum(np.asarray(r, dtype=float), 1e-6)
    f0_safe = np.maximum(np.asarray(f_0, dtype=float), 1e-3)
    gmax_safe = np.maximum(np.asarray(g_max, dtype=float), 1e-300)

    f_1 = f0_safe / np.sqrt(r_safe)
    f_2 = f0_safe * np.sqrt(r_safe)
    ratio_safe = np.maximum((1.0 + r_safe) / r_safe, 1e-300)

    norm_db = 20.0 * np.log10(ratio_safe)
    hp_db = 10.0 * np.log10(((f / f_1) ** 2) / (1.0 + (f / f_1) ** 2))
    lp_db = -10.0 * np.log10(1.0 + (f / f_2) ** 2)
    return 20.0 * np.log10(gmax_safe) + norm_db + hp_db + lp_db

  pip_picco = FitPipeline(
      model=modello_shaper_2poli_picco,
      param_names=["G_max", "f_0", "r"],
      p0=[GMAX_P0, 12.9e3, 1.0],
      limits={"G_max": GMAX_LIM, "f_0": (1.0e3, 100e3), "r": (1.0, 50.0)},
      run_minos=True,
      verbose=True,
  )
  res_picco = pip_picco.fit(x_fit, y_fit, err_y=ey_fit)

  gmax_2 = float(res_picco["G_max"].valore)
  gmax_2_err = float(res_picco["G_max"].err_hesse)
  f0_2 = float(res_picco["f_0"].valore)
  f0_2_err = float(res_picco["f_0"].err_hesse)
  r_2 = float(res_picco["r"].valore)
  r_2_err = float(res_picco["r"].err_hesse)
  g_peak_2_db = float(20.0 * np.log10(gmax_2))

  crea_grafico_bode_shaper_2poli(
      y_dense_curve=lambda x: modello_shaper_2poli_picco(x, gmax_2, f0_2, r_2),
      g_peak_db=g_peak_2_db,
      f_peak_hz=f0_2,
      res_obj=res_picco,
      fit_label=r"Fit shaper 2 poli ($f_0, r$)",
      summary_lines=[
          rf"$\chi^2/\mathrm{{dof}} = {float(res_picco.chi2):.1f}/{int(res_picco.dof)} = {float(res_picco.chi2_rid):.2f}$",
          rf"$G_{{\max}} = {fmt_val_err_1sig(gmax_2, gmax_2_err).strip('$')}$",
          rf"$f_0 = \left({fmt_val_err_1sig(f0_2 / 1e3, f0_2_err / 1e3).strip('$')}\right)\,\mathrm{{kHz}}$",
          rf"$r = {fmt_val_err_1sig(r_2, r_2_err).strip('$')}$",
      ],
      output_path=OUT_DIR / "shaper_bode_2poli_picco_residui.png",
  )

  plt.show()


if __name__ == "__main__":
  main()