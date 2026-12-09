from __future__ import annotations

import math
from pathlib import Path
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from LabPhysicsTools import FitPipeline, plot_typo

# ================= SWITCH CON / SENZA BIAS =================
USE_BIAS = True  # False -> catena senza bias | True -> catena con bias

SIM_ROOT = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "ANALISI_DATI/SIMULAZIONI"
)
OUT_IMG_DIR = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "PRESENTAZIONE/IMMAGINI"
)

CONFIG_LIN = {
    False: {
        "tag": "no_bias",
        "csv_path": (
            SIM_ROOT
            / "sim_catena_no_bias_linearita"
            / "risultati_sim_catena_no_bias_linearita.csv"
        ),
        "m_p0": 0.019,
        "t_max_fit_us": 12.5,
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
        "t_max_fit_us": 12.5,
        "x_max": 480.0,
        "y_min": -0.20,
        "y_max": 5.00,
    },
}

cfg = CONFIG_LIN[USE_BIAS]
mode_tag = str(cfg["tag"])
# ===========================================================

# ================= STILE E DIMENSIONI =================
plt.rcParams["axes.linewidth"] = 1.5
FIG_SIZE = (14, 12)
HLINE_WIDTH = 1.6

STYLE_KW = {
    "textsize": 24.0,
    "labelsize": 24,
    "ticksize": 20,
    "legendsize": 20,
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
  """Applica tacche, griglia e spessore bordi coerente."""
  plot_typo.apply_academic_ticks_and_grid(
      ax, scale_x="linear", scale_y="linear", **TICKS_KW
  )
  for spine in ax.spines.values():
    spine.set_linewidth(1.5)


def make_legend(ax: plt.Axes, loc: str = "upper left", ncol: int = 1) -> None:
  """Crea la legenda con cornice squadrata coerente."""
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

df = pd.read_csv(Path(cfg["csv_path"]))

x_all = df["Qin_pC"].to_numpy(dtype=float)
y_all = df["Vout_exp_V"].to_numpy(dtype=float)
vdiv_all = df["Vdiv_V"].to_numpy(dtype=float)
err_y_all = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_all

t_max_fit = float(cfg["t_max_fit_us"])
if "T_us" in df.columns:
  mask_fit = df["T_us"].to_numpy(dtype=float) <= t_max_fit
else:
  mask_fit = x_all <= 190.0
mask_excl = ~mask_fit

x_fit, y_fit, ey_fit = x_all[mask_fit], y_all[mask_fit], err_y_all[mask_fit]
x_excl, y_excl, ey_excl = x_all[mask_excl], y_all[mask_excl], err_y_all[mask_excl]
err_x_fit = np.zeros_like(x_fit)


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
    x_fit, y_fit, err_x=err_x_fit, err_y=ey_fit, odr_lin_Newton=True
)

m_fit = float(res_lin["m"].valore)
m_err = float(res_lin["m"].err_hesse)

fig = plt.figure(figsize=FIG_SIZE)
gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
gs.update(hspace=0.0)

ax_main = fig.add_subplot(gs[0, 0])
ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

x_max = float(cfg["x_max"])
x_dense = np.linspace(0.0, x_max, 400)
ax_main.plot(
    x_dense,
    retta_linearita(x_dense, *res_lin.valori()),
    color="#1f77b4",
    lw=1.6,
    label=rf"Fit lineare ODR ($m = {fmt_val_err_1sig(m_fit, m_err).strip('$')}\,\mathrm{{V/pC}}$)",
    zorder=2,
)

if "V2_dV_sim_V" in df.columns:
  ax_main.plot(
      df["Qin_pC"].to_numpy(dtype=float),
      df["V2_dV_sim_V"].to_numpy(dtype=float),
      color="#ff7f0e",
      ls="--",
      lw=1.6,
      label=r"Simulazione LTspice",
      zorder=2,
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
      fmt="s",
      markersize=6,
      color="#d62728",
      ecolor="#d62728",
      elinewidth=1.0,
      capsize=3,
      capthick=1.0,
      label=rf"Esclusi dal fit ($N = {len(x_excl)}$)",
      zorder=3,
  )

ax_res.errorbar(
    x_fit,
    res_lin.residui,
    yerr=res_lin.sigma_tot,
    fmt="o",
    markersize=6,
    color="black",
    ecolor="black",
    elinewidth=1.0,
    capsize=3,
    capthick=1.0,
    zorder=3,
)
ax_res.axhline(0.0, color="#1f77b4", ls="--", lw=HLINE_WIDTH, zorder=2)

style_axis(ax_main)
style_axis(ax_res)
ax_main.tick_params(axis="x", labelbottom=False)

ax_main.set_xlim(0.0, x_max)
ax_main.set_ylim(float(cfg["y_min"]), float(cfg["y_max"]))
ax_main.yaxis.set_major_locator(ticker.MultipleLocator(0.5))

max_dev = float(np.max(np.abs(res_lin.residui) + res_lin.sigma_tot))
ax_res.set_ylim(-1.25 * max_dev, 1.25 * max_dev)
ax_res.yaxis.set_major_locator(
    ticker.MaxNLocator(nbins=3, symmetric=True, prune="both")
)

ax_main.set_ylabel(r"$V_{\mathrm{out}}$ $[\mathrm{V}]$")
ax_res.set_ylabel(r"Residui $[\mathrm{V}]$")
ax_res.set_xlabel(r"$Q_{\mathrm{in}}$ $[\mathrm{pC}]$")

make_legend(ax_main, loc="upper left", ncol=1)

OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
out_pdf = OUT_IMG_DIR / f"linearita_catena_{mode_tag}_fit_residui.pdf"

fig.tight_layout(pad=0.25)
fig.savefig(
    out_pdf,
    format="pdf",
    bbox_inches="tight",
    pad_inches=0.02,
    dpi=300,
)
plt.show()