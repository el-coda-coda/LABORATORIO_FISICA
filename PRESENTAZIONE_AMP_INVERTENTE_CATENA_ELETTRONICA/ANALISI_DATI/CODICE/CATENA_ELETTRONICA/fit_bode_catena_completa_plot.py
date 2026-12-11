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
OUT_DIR = DEFAULT_BASE_DIR / "PRESENTAZIONE/IMMAGINI"

CONFIG_CATENA = {
    False: {
        "tag": "no_bias",
        "csv_path": (
            SIM_ROOT
            / "sim_catena_no_bias_freq_0pF"
            / "risultati_sim_catena_no_bias_freq_0pF.csv"
        ),
        "a0_p0": 10.2,
        "a0_fixed": None,
        "a0_lim": (1.0, 30.0),
    },
    True: {
        "tag": "bias",
        "csv_path": (
            SIM_ROOT
            / "sim_catena_bias_freq_0pF"
            / "risultati_sim_catena_bias_freq_0pF.csv"
        ),
        "a0_p0": 6.4,
        "a0_fixed": None,
        "a0_lim": (1.0, 25.0),
    },
}

cfg = CONFIG_CATENA[USE_BIAS]
mode_tag = str(cfg["tag"])
# ===========================================================

# ================= STILE E DIMENSIONI =================
HLINE_WIDTH = 1.6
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


def calcola_f3db_2poli(f1: float, f2: float) -> float:
  return float(
      brentq(
          lambda f: (1.0 + (f / f1) ** 2) * (1.0 + (f / f2) ** 2) - 2.0,
          1.0,
          1e7,
      )
  )


def style_axis(ax: plt.Axes) -> None:
  """Applica tacche, griglia, dimensioni tick e spessore bordi coerente."""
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


plot_typo.setup_academic_style(**DEFAULT_STYLE_KW)
plt.rcParams["axes.linewidth"] = 1.5

df = pd.read_csv(Path(cfg["csv_path"]))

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
# Conversione errore relativo in dB: d(20 log10 H) = (20 / ln(10)) * (dH / H)
err_y_all = (20.0 / np.log(10.0)) * (err_H_all / H_all)

finite_mask = (
    np.isfinite(freq_all)
    & np.isfinite(y_all)
    & np.isfinite(err_y_all)
    & (freq_all > 0.0)
    & (err_y_all > 0.0)
)
mask_valid = finite_mask #& ((freq_all <= 70e3) | (freq_all >= 200e3))
ask_valid = finite_mask #& ((freq_all <= 70e3) | (freq_all >= 200e3))
mask_excl = finite_mask & (~mask_valid)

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

# Plateau a bassa frequenza (f <= 300 Hz) se a0_fixed is None
mask_plat = x_fit <= 300.0
H_fit = H_all[mask_valid]
A0_plateau = (
    float(np.mean(H_fit[mask_plat]))
    if np.any(mask_plat)
    else float(H_fit[0])
)
A0_fix_val = (
    float(cfg["a0_fixed"]) if cfg["a0_fixed"] is not None else A0_plateau
)

has_sim_db = "a_db_sim" in df.columns and np.any(np.isfinite(df["a_db_sim"]))
y_sim_all = (
    df["a_db_sim"].to_numpy(dtype=float) if has_sim_db else None
)

OUT_DIR.mkdir(parents=True, exist_ok=True)


def crea_grafico_bode_catena(
    model_fn,
    a0_ref: float,
    f3db_val: float,
    res_obj,
    fit_label: str,
    output_path: Path,
) -> None:
  fig = plt.figure(figsize=DEFAULT_FIG_SIZE)
  gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
  gs.update(hspace=0.0)

  ax_main = fig.add_subplot(gs[0, 0])
  ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

  x_min = 0.6 * float(np.nanmin(freq_all[finite_mask]))
  x_max = 1.6 * float(np.nanmax(freq_all[finite_mask]))
  x_dense = np.geomspace(x_min, x_max, 600)

  ax_main.plot(
      x_dense,
      model_fn(x_dense),
      color=COLOR_FIT_1,
      lw=1.8,
      label=fit_label,
      zorder=2,
  )

  if has_sim_db and y_sim_all is not None:
    m_sim = finite_mask & np.isfinite(y_sim_all)
    ax_main.plot(
        freq_all[m_sim],
        y_sim_all[m_sim],
        color=COLOR_VOUT_SIM,
        ls="--",
        lw=1.8,
        label=r"Simulazione LTspice",
        zorder=2,
    )

  g_3db = 20.0 * np.log10(a0_ref) - 3.0103
  ax_main.axhline(
      g_3db,
      color=COLOR_VIN_EXP,
      ls=":",
      lw=HLINE_WIDTH,
      label=rf"Soglia $-3\,\mathrm{{dB}}$ ($\approx {g_3db:.2f}\,\mathrm{{dB}}$)",
      zorder=1,
  )
  ax_main.axvline(
      f3db_val,
      color=COLOR_VIN_EXP,
      ls="--",
      lw=HLINE_WIDTH,
      alpha=0.85,
      label=rf"$f_{{-3\,\mathrm{{dB}}}} \approx {f3db_val / 1e3:.2f}\,\mathrm{{kHz}}$",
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
      label=rf"$|H(f)|\,[\mathrm{{dB}}]$ ($N={len(x_fit)}$)",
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

  # --- Pannello residui normali: Fit + Esclusi + Simulazione LTspice ---
  res_fit = y_fit - model_fn(x_fit)
  ax_res.errorbar(
      x_fit,
      res_fit,
      yerr=ey_fit,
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

  devs: list[float] = [float(np.nanmax(np.abs(res_fit) + ey_fit))]

  if np.any(mask_excl):
    res_excl = y_excl - model_fn(x_excl)
    ax_res.errorbar(
        x_excl,
        res_excl,
        yerr=ey_excl,
        fmt="s",
        markersize=6,
        color=COLOR_VIN_EXP,
        ecolor=COLOR_VIN_EXP,
        elinewidth=1.0,
        capsize=3.0,
        capthick=1.0,
        label=r"Esclusi (Exp $-$ Fit)",
        zorder=3,
    )
    devs.append(float(np.nanmax(np.abs(res_excl) + ey_excl)))

  if has_sim_db and y_sim_all is not None:
    m_sim = finite_mask & np.isfinite(y_sim_all)
    res_sim_all = y_all[m_sim] - y_sim_all[m_sim]
    ax_res.errorbar(
        freq_all[m_sim],
        res_sim_all,
        yerr=err_y_all[m_sim],
        fmt="o",
        markersize=6,
        color=COLOR_VOUT_SIM,
        ecolor=COLOR_VOUT_SIM,
        elinewidth=1.0,
        capsize=3.0,
        capthick=1.0,
        label=r"Exp $-$ Sim",
        zorder=2,
    )
    devs.append(float(np.nanmax(np.abs(res_sim_all) + err_y_all[m_sim])))

  finite_devs = [d for d in devs if np.isfinite(d) and d > 0.0]
  max_dev = max(finite_devs) if finite_devs else 1.0

  ax_res.axhline(0.0, color=COLOR_FIT_1, ls="--", lw=HLINE_WIDTH, zorder=1)

  style_axis(ax_main)
  style_axis(ax_res)
  ax_main.tick_params(axis="x", labelbottom=False)

  ax_main.set_xlim(x_min, x_max)
  y_min = float(np.floor(np.nanmin(y_all[finite_mask]) - 5.0))
  y_max = float(np.ceil(np.nanmax(y_all[finite_mask]) + 6.0))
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

  make_legend(ax_main, loc="lower left", ncol=1)
  if has_sim_db or np.any(mask_excl):
    make_legend(ax_res, loc="upper left", ncol=2)

  fig.tight_layout(pad=0.25)
  fig.savefig(
      output_path,
      format="png",
      bbox_inches="tight",
      pad_inches=0.05,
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
    model_fn=lambda x: modello_bode_2poli_deg(x, a0_2p, fp_2p),
    a0_ref=a0_2p,
    f3db_val=f3db_2p,
    res_obj=res_2p,
    fit_label=(
        rf"Fit 2 poli ($A_0 = {fmt_val_err_1sig(a0_2p, a0_2p_err).strip('$')}$, "
        rf"$f_p = \left({fmt_val_err_1sig(fp_2p / 1e3, fp_2p_err / 1e3).strip('$')}\right)\,\mathrm{{kHz}}$)"
    ),
    output_path=OUT_DIR / f"catena_bode_modulo_2poli_{mode_tag}_residui.png",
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
    p0=[a0_p0, 9.5e3, 17.0e3],
    limits={"A0": a0_lim, "f_1": (500.0, 200e3), "f_2": (500.0, 500e3)},
    run_minos=True,
    verbose=True,
)
res_3p = pip_3p.fit(x_fit, y_fit, err_y=ey_fit)

a0_3p = float(res_3p["A0"].valore)
f1_3p = float(res_3p["f_1"].valore)
f2_3p = float(res_3p["f_2"].valore)
f3db_3p = calcola_f3db_2poli(f1_3p, f2_3p)

crea_grafico_bode_catena(
    model_fn=lambda x: modello_bode_2poli_dist(x, a0_3p, f1_3p, f2_3p),
    a0_ref=a0_3p,
    f3db_val=f3db_3p,
    res_obj=res_3p,
    fit_label=(
        rf"Fit 2 poli distinti ($f_1 = {f1_3p / 1e3:.1f}\,\mathrm{{kHz}}$, "
        rf"$f_2 = {f2_3p / 1e3:.1f}\,\mathrm{{kHz}}$)"
    ),
    output_path=OUT_DIR
    / f"catena_bode_modulo_2poli_distinti_{mode_tag}_residui.png",
)

# ==============================================================================
# GRAFICO C: MODELLO A 2 POLI DISTINTI CON A0 FISSATO (f_1, f_2)
# ==============================================================================
pip_fix_a0 = FitPipeline(
    model=modello_bode_2poli_dist,
    param_names=["A0", "f_1", "f_2"],
    p0=[A0_fix_val, 9.5e3, 17.0e3],
    limits={"f_1": (500.0, 200e3), "f_2": (500.0, 500e3)},
    fixed={"A0": True},
    run_minos=True,
    verbose=True,
)
res_fix_a0 = pip_fix_a0.fit(x_fit, y_fit, err_y=ey_fit)

f1_c = float(res_fix_a0["f_1"].valore)
f2_c = float(res_fix_a0["f_2"].valore)
f3db_c = calcola_f3db_2poli(f1_c, f2_c)

crea_grafico_bode_catena(
    model_fn=lambda x: modello_bode_2poli_dist(x, A0_fix_val, f1_c, f2_c),
    a0_ref=A0_fix_val,
    f3db_val=f3db_c,
    res_obj=res_fix_a0,
    fit_label=(
        rf"Fit $A_0={A0_fix_val:.2f}$ fisso ($f_1 = {f1_c / 1e3:.1f}\,\mathrm{{kHz}}$, "
        rf"$f_2 = {f2_c / 1e3:.1f}\,\mathrm{{kHz}}$)"
    ),
    output_path=OUT_DIR
    / f"catena_bode_modulo_2poli_A0fisso_{mode_tag}_residui.png",
)

# ==============================================================================
# GRAFICO D: MODELLO RIPARAMETRIZZATO ORTOGONALE (A0, f_0, r)
# ==============================================================================
def modello_bode_2poli_ortogonale(
    f: np.ndarray, a0: float, f_0: float, r: float
) -> np.ndarray:
  f_1 = f_0 / np.sqrt(r)
  f_2 = f_0 * np.sqrt(r)
  return (
      20.0 * np.log10(a0)
      - 10.0 * np.log10(1.0 + (f / f_1) ** 2)
      - 10.0 * np.log10(1.0 + (f / f_2) ** 2)
  )


pip_orth = FitPipeline(
    model=modello_bode_2poli_ortogonale,
    param_names=["A0", "f_0", "r"],
    p0=[a0_p0, 12.7e3, 1.8],
    limits={"A0": a0_lim, "f_0": (500.0, 200e3), "r": (1.0, 20.0)},
    run_minos=True,
    verbose=True,
)
res_orth = pip_orth.fit(x_fit, y_fit, err_y=ey_fit)

a0_d = float(res_orth["A0"].valore)
f0_d = float(res_orth["f_0"].valore)
f0_d_err = float(res_orth["f_0"].err_hesse)
r_d = float(res_orth["r"].valore)
r_d_err = float(res_orth["r"].err_hesse)
f1_d = f0_d / np.sqrt(r_d)
f2_d = f0_d * np.sqrt(r_d)
f3db_d = calcola_f3db_2poli(f1_d, f2_d)

crea_grafico_bode_catena(
    model_fn=lambda x: modello_bode_2poli_ortogonale(x, a0_d, f0_d, r_d),
    a0_ref=a0_d,
    f3db_val=f3db_d,
    res_obj=res_orth,
    fit_label=(
        rf"Fit 2 poli ($f_0 = \left({fmt_val_err_1sig(f0_d / 1e3, f0_d_err / 1e3).strip('$')}\right)\,\mathrm{{kHz}}$, "
        rf"$r = {fmt_val_err_1sig(r_d, r_d_err).strip('$')}$)"
    ),
    output_path=OUT_DIR
    / f"catena_bode_modulo_2poli_ortogonale_{mode_tag}_residui.png",
)

plt.show()