from __future__ import annotations

import math
from pathlib import Path
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from LabPhysicsTools import FitPipeline, plot_typo
from waveform_sync_plot import (
    DEFAULT_BASE_DIR,
    DEFAULT_FIG_SIZE,
    DEFAULT_STYLE_KW,
    DEFAULT_TICKS_KW,
)

try:
  from impostazioni_colori import (
      COLOR_FIT_1,
      COLOR_VIN_EXP,
      COLOR_VOUT_EXP,
      COLOR_VOUT_SIM,
  )
except ImportError:
  COLOR_VOUT_EXP = "tab:blue"
  COLOR_VOUT_SIM = "#2ca02c"
  COLOR_VIN_EXP = "tab:red"
  COLOR_FIT_1 = "#ff7f0e"

# ================= SWITCH CON / SENZA BIAS =================
USE_BIAS = True  # False -> catena senza bias | True -> catena con bias

SIM_ROOT = DEFAULT_BASE_DIR / "ANALISI_DATI/SIMULAZIONI"
OUT_IMG_DIR = DEFAULT_BASE_DIR / "PRESENTAZIONE/IMMAGINI"

CONFIG_LIN = {
    False: {
        "tag": "no_bias",
        "csv_path": (
            SIM_ROOT
            / "sim_catena_no_bias_linearita"
            / "risultati_sim_catena_no_bias_linearita.csv"
        ),
        "m_p0": 0.019,
        "t_max_fit_us": 11.5,
        "x_max": 195.0,
        "y_min": -0.15,
        "y_max": 3.85,
    },
    True: {
        "tag": "bias",
        "csv_path": (
            SIM_ROOT
            / "sim_catena_bias_linearita"
            / "risultati_sim_catena_bias_linearita.csv"
        ),
        "m_p0": 0.012,
        "t_max_fit_us": 10.5,
        "x_max": 480.0,
        "y_min": -0.20,
        "y_max": 5.00,
    },
}

cfg = CONFIG_LIN[USE_BIAS]
mode_tag = str(cfg["tag"])
# ===========================================================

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
  """Applica tacche, griglia, dimensioni tick e spessore bordi coerente."""
  plot_typo.apply_academic_ticks_and_grid(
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
  """Crea la legenda con cornice squadrata coerente."""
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


def main() -> None:
  plot_typo.setup_academic_style(**DEFAULT_STYLE_KW)
  plt.rcParams["axes.linewidth"] = 1.5

  df = pd.read_csv(Path(cfg["csv_path"]))

  x_all = df["Qin_pC"].to_numpy(dtype=float)
  y_all = df["Vout_exp_V"].to_numpy(dtype=float)
  vdiv_all = df["Vdiv_V"].to_numpy(dtype=float)
  err_y_all = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_all
  err_x_all = x_all * (27.0/67.0e3)

  t_max_fit = float(cfg["t_max_fit_us"])
  if "T_us" in df.columns:
    mask_fit = df["T_us"].to_numpy(dtype=float) <= t_max_fit
  else:
    mask_fit = x_all <= 190.0
  mask_excl = ~mask_fit

  x_fit, y_fit, ey_fit, ex_fit = x_all[mask_fit], y_all[mask_fit], err_y_all[mask_fit], err_x_all[mask_fit]
  x_excl, y_excl, ey_excl, ex_excl = x_all[mask_excl], y_all[mask_excl], err_y_all[mask_excl], err_x_all[mask_excl]

  def retta_linearita(q_in: np.ndarray, m: float, q: float) -> np.ndarray:
    return m * q_in + q

  pip_lin = FitPipeline(
      model=retta_linearita,
      param_names=["m", "q"],
      p0=[float(cfg["m_p0"]), 0.0],
      run_minos=True,
      verbose=True,
  )
  res_lin = pip_lin.fit(
      x_fit, y_fit, err_x=ex_fit, err_y=ey_fit, odr_lin_Newton=True
  )

  m_fit = float(res_lin["m"].valore)
  m_err = float(res_lin["m"].err_hesse)
  q_fit = float(res_lin["q"].valore)
  q_err = float(res_lin["q"].err_hesse)

  v_sim_all = (
      df["V2_dV_sim_V"].to_numpy(dtype=float)
      if "V2_dV_sim_V" in df.columns
      else None
  )
  has_valid_sim = v_sim_all is not None and np.all(np.isfinite(v_sim_all))

  fig = plt.figure(figsize=DEFAULT_FIG_SIZE)
  gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
  gs.update(hspace=0.0)

  ax_main = fig.add_subplot(gs[0, 0])
  ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

  x_max = float(cfg["x_max"])
  x_dense = np.linspace(0.0, x_max, 400)
  fit_vals = res_lin.valori()
  ax_main.plot(
      x_dense,
      retta_linearita(x_dense, *fit_vals),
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
      xerr=ex_fit,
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

  # --- Pannello residui: Fit lineare (inclusi + esclusi) + Simulazione LTspice (tutti) ---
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

  if np.any(mask_excl):
    res_excl = y_excl - retta_linearita(x_excl, *fit_vals)
    ax_res.errorbar(
        x_excl,
        res_excl,
        yerr=ey_excl,
        fmt="s",
        markersize=6,
        color=COLOR_VIN_EXP,
        ecolor=COLOR_VIN_EXP,
        elinewidth=1.0,
        capsize=3,
        capthick=1.0,
        label=r"Esclusi (Exp $-$ Fit)",
        zorder=3,
    )
    max_dev = max(max_dev, float(np.max(np.abs(res_excl) + ey_excl)))

  if has_valid_sim:
    res_sim_all = y_all - v_sim_all
    ax_res.errorbar(
        x_all,
        res_sim_all,
        yerr=err_y_all,
        fmt="o",
        markersize=6,
        color=COLOR_VOUT_SIM,
        ecolor=COLOR_VOUT_SIM,
        elinewidth=1.0,
        capsize=3,
        capthick=1.0,
        label=r"Exp $-$ Sim",
        zorder=2,
    )
    max_dev = max(max_dev, float(np.max(np.abs(res_sim_all) + err_y_all)))

  ax_res.axhline(0.0, color=COLOR_FIT_1, ls="--", lw=HLINE_WIDTH, zorder=1)

  style_axis(ax_main)
  style_axis(ax_res)
  ax_main.tick_params(axis="x", labelbottom=False)

  ax_main.set_xlim(0.0, x_max)
  ax_main.set_ylim(float(cfg["y_min"]), float(cfg["y_max"]))
  ax_main.yaxis.set_major_locator(ticker.MultipleLocator(0.5))

  ax_res.set_ylim(-1.25 * max_dev, 1.25 * max_dev)
  ax_res.yaxis.set_major_locator(
      ticker.MaxNLocator(nbins=3, symmetric=True, prune="both")
  )

  ax_main.set_ylabel(
      r"$V_{\mathrm{out}}$ $[\mathrm{V}]$",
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
  if has_valid_sim or np.any(mask_excl):
    make_legend(ax_res, loc="upper left", ncol=2)

  print(f"\n=== FIT LINEARITÀ CATENA ({mode_tag}) ===")
  print(f"m = {m_fit:.6e} +/- {m_err:.6e} V/pC")
  print(f"q = {q_fit:.6f} +/- {q_err:.6f} V")
  print(f"chi2/dof = {res_lin.chi2_rid:.3f}")

  OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
  out_png = OUT_IMG_DIR / f"linearita_catena_{mode_tag}_fit_residui.png"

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