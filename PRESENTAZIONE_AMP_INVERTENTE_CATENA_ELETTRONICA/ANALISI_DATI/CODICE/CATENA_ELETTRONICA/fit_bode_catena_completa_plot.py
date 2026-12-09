from __future__ import annotations

import math
from pathlib import Path
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from LabPhysicsTools import FitPipeline, plot_typo

# ================= SWITCH CON / SENZA BIAS =================
USE_BIAS = False  # False -> catena senza bias | True -> catena con bias

SIM_ROOT = (
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "ANALISI_DATI/SIMULAZIONI"
)
OUT_DIR = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "PRESENTAZIONE/IMMAGINI"
)

CONFIG_CATENA = {
    False: {
        "tag": "no_bias",
        "csv_path": (
            f"{SIM_ROOT}/sim_catena_no_bias_freq_0pF/"
            "risultati_sim_catena_no_bias_freq_0pF.csv"
        ),
        "a0_p0": 10.2,
        "a0_lim": (1.0, 30.0),
    },
    True: {
        "tag": "bias",
        "csv_path": (
            f"{SIM_ROOT}/sim_catena_bias_freq_0pF/"
            "risultati_sim_catena_bias_freq_0pF.csv"
        ),
        "a0_p0": 6.8,
        "a0_lim": (1.0, 25.0),
    },
}

cfg = CONFIG_CATENA[USE_BIAS]
mode_tag = str(cfg["tag"])
# ===========================================================

# ================= STILE E DIMENSIONI =================
plt.rcParams["axes.linewidth"] = 1.5
FIG_SIZE = (14, 12)
LINE_WIDTH = 1.6

STYLE_KW = {
    "textsize": 24.0,
    "labelsize": 24,
    "ticksize": 20,
    "legendsize": 19,
}
TICKS_KW = {
    "major_len": 12,
    "minor_len": 6,
    "major_width": 1.8,
    "minor_width": 1.5,
}
# ======================================================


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
  plot_typo.apply_academic_ticks_and_grid(
      ax, scale_x="log", scale_y="linear", **TICKS_KW
  )
  for spine in ax.spines.values():
    spine.set_linewidth(1.5)


def make_legend(ax: plt.Axes, loc: str = "lower left", ncol: int = 1) -> None:
  leg = ax.legend(
      loc=loc,
      frameon=True,
      fancybox=False,
      facecolor="white",
      edgecolor="black",
      framealpha=1.0,
      borderpad=0.4,
      handlelength=1.5,
      ncol=ncol,
  )
  leg.get_frame().set_linewidth(1.2)


plot_typo.setup_academic_style(**STYLE_KW)

df = pd.read_csv(cfg["csv_path"])

order = np.argsort(df["freq_hz"].to_numpy(dtype=float))
df = df.iloc[order].reset_index(drop=True)

freq_all = df["freq_hz"].to_numpy(dtype=float)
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

# Eventuale esclusione punti a SNR bassissimo (es. f_all <= 400e3 per N=15)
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

OUT_DIR.mkdir(parents=True, exist_ok=True)


def crea_grafico_bode_catena(
    y_dense_curve,
    a0_ref: float,
    f3db_val: float,
    res_obj,
    fit_label: str,
    output_path: Path,
) -> None:
  fig = plt.figure(figsize=FIG_SIZE)
  gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
  gs.update(hspace=0.0)

  ax_main = fig.add_subplot(gs[0, 0])
  ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

  x_min = 0.6 * np.min(freq_all)
  x_max = 1.6 * np.max(freq_all)
  x_dense = np.geomspace(x_min, x_max, 600)

  ax_main.plot(
      x_dense,
      y_dense_curve(x_dense),
      color="#1f77b4",
      lw=LINE_WIDTH,
      label=fit_label,
      zorder=2,
  )

  if "a_db_sim" in df.columns and np.any(np.isfinite(df["a_db_sim"])):
    ax_main.plot(
        freq_all,
        df["a_db_sim"].to_numpy(dtype=float),
        color="#ff7f0e",
        ls="--",
        lw=LINE_WIDTH,
        label=r"Simulazione LTspice",
        zorder=2,
    )

  g_3db = 20.0 * np.log10(a0_ref) - 3.0103
  ax_main.axhline(
      g_3db,
      color="#d62728",
      ls=":",
      lw=LINE_WIDTH,
      label=rf"Soglia $-3\,\mathrm{{dB}}$ ($\approx {g_3db:.2f}\,\mathrm{{dB}}$)",
      zorder=1,
  )
  ax_main.axvline(
      f3db_val,
      color="#d62728",
      ls="--",
      lw=LINE_WIDTH,
      alpha=0.8,
      label=rf"$f_{{-3\,\mathrm{{dB}}}} \approx {f3db_val / 1e3:.2f}\,\mathrm{{kHz}}$",
      zorder=1,
  )

  ax_main.errorbar(
      x_fit,
      y_fit,
      yerr=ey_fit,
      fmt="o",
      markersize=6,
      color="black",
      ecolor="black",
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
        color="#d62728",
        ecolor="#d62728",
        elinewidth=1.0,
        capsize=3.0,
        capthick=1.0,
        label=r"Dati esclusi dal fit",
        zorder=3,
    )

  ax_res.errorbar(
      x_fit,
      res_obj.residui,
      yerr=res_obj.sigma_tot,
      fmt="o",
      markersize=6,
      color="black",
      ecolor="black",
      elinewidth=1.0,
      capsize=3.0,
      capthick=1.0,
      zorder=3,
  )
  ax_res.axhline(0.0, color="#1f77b4", ls="--", lw=LINE_WIDTH, zorder=2)

  style_axis(ax_main)
  style_axis(ax_res)
  ax_main.tick_params(axis="x", labelbottom=False)

  ax_main.set_xlim(x_min, x_max)
  y_min = np.floor(np.min(y_all) - 5.0)
  y_max = np.ceil(np.max(y_all) + 6.0)
  ax_main.set_ylim(y_min, y_max)
  ax_main.yaxis.set_major_locator(ticker.MultipleLocator(10.0))

  max_dev = float(np.max(np.abs(res_obj.residui) + res_obj.sigma_tot))
  ax_res.set_ylim(-1.25 * max_dev, 1.25 * max_dev)
  ax_res.yaxis.set_major_locator(
      ticker.MaxNLocator(nbins=3, symmetric=True, prune="both")
  )

  ax_main.set_ylabel(r"$|H(f)|$ $[\mathrm{dB}]$")
  ax_res.set_ylabel(r"Residui $[\mathrm{dB}]$")
  ax_res.set_xlabel(r"Frequenza $f$ $[\mathrm{Hz}]$")

  make_legend(ax_main, loc="lower left", ncol=1)

  fig.tight_layout(pad=0.25)
  fig.savefig(
      output_path,
      format="pdf",
      bbox_inches="tight",
      pad_inches=0.02,
      dpi=300,
  )


a0_p0 = float(cfg["a0_p0"])
a0_lim = cfg["a0_lim"]

# ==============================================================================
# GRAFICO A: MODELLO A 2 POLI COINCIDENTI (A0, f_p)
# ==============================================================================
def modello_bode_2poli_deg(f: np.ndarray, a0: float, f_p: float) -> np.ndarray:
  return 20.0 * np.log10(a0) - 20.0 * np.log10(1.0 + (f / f_p) ** 2)


pip_2p = FitPipeline(
    model=modello_bode_2poli_deg,
    param_names=["A0", "f_p"],
    p0=[a0_p0, 12.0e3],
    limits={"A0": a0_lim, "f_p": (500.0, 200e3)},
    run_minos=True,
    verbose=True,
)
res_2p = pip_2p.fit(x_fit, y_fit, err_y=ey_fit)

a0_2p = float(res_2p["A0"].valore)
a0_2p_err = float(res_2p["A0"].err_hesse)
fp_2p = float(res_2p["f_p"].valore)
fp_2p_err = float(res_2p["f_p"].err_hesse)
f3db_2p = fp_2p * np.sqrt(np.sqrt(2.0) - 1.0)

crea_grafico_bode_catena(
    y_dense_curve=lambda x: modello_bode_2poli_deg(x, a0_2p, fp_2p),
    a0_ref=a0_2p,
    f3db_val=f3db_2p,
    res_obj=res_2p,
    fit_label=(
        rf"Fit 2 poli ($A_0 = {fmt_val_err_1sig(a0_2p, a0_2p_err).strip('$')}$, "
        rf"$f_p = \left({fmt_val_err_1sig(fp_2p / 1e3, fp_2p_err / 1e3).strip('$')}\right)\,\mathrm{{kHz}}$)"
    ),
    output_path=OUT_DIR / f"catena_bode_modulo_2poli_{mode_tag}_residui.pdf",
)

# ==============================================================================
# GRAFICO B: MODELLO A 2 POLI DISTINTI (A0, f_1, f_2)
# ==============================================================================
def modello_bode_2poli_dist(
    f: np.ndarray, a0: float, f_1: float, f_2: float
) -> np.ndarray:
  return (
      20.0 * np.log10(a0)
      - 10.0 * np.log10(1.0 + (f / f_1) ** 2)
      - 10.0 * np.log10(1.0 + (f / f_2) ** 2)
  )


pip_3p = FitPipeline(
    model=modello_bode_2poli_dist,
    param_names=["A0", "f_1", "f_2"],
    p0=[a0_p0, 11.5e3, 12.5e3],
    limits={"A0": a0_lim, "f_1": (500.0, 200e3), "f_2": (500.0, 500e3)},
    run_minos=True,
    verbose=True,
)
res_3p = pip_3p.fit(x_fit, y_fit, err_y=ey_fit)

a0_3p = float(res_3p["A0"].valore)
a0_3p_err = float(res_3p["A0"].err_hesse)
f1_3p = float(res_3p["f_1"].valore)
f2_3p = float(res_3p["f_2"].valore)
f3db_3p = float(
    brentq(
        lambda f: (1.0 + (f / f1_3p) ** 2) * (1.0 + (f / f2_3p) ** 2) - 2.0,
        1.0,
        1e7,
    )
)

crea_grafico_bode_catena(
    y_dense_curve=lambda x: modello_bode_2poli_dist(x, a0_3p, f1_3p, f2_3p),
    a0_ref=a0_3p,
    f3db_val=f3db_3p,
    res_obj=res_3p,
    fit_label=(
        rf"Fit 2 poli distinti ($f_1 = {f1_3p / 1e3:.1f}\,\mathrm{{kHz}}$, "
        rf"$f_2 = {f2_3p / 1e3:.1f}\,\mathrm{{kHz}}$)"
    ),
    output_path=OUT_DIR
    / f"catena_bode_modulo_2poli_distinti_{mode_tag}_residui.pdf",
)

plt.show()