import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec
from LabPhysicsTools import FitPipeline, plot_typo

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
    core = f"{val:.3f}"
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
  plot_typo.apply_academic_ticks_and_grid(ax, scale_x="linear", scale_y="linear", **TICKS_KW)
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

df = pd.read_csv(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "ANALISI_DATI/SIMULAZIONI/sim_amp_inv_vtc/risultati_sim_amp_inv_vtc.csv"
)


def parse_vdiv(val: str) -> float:
  s = str(val).strip()
  return float(s[:-2]) * 1e-3 if s.endswith("mV") else float(s[:-1])


vdiv_in = df["vdiv_in"].apply(parse_vdiv).to_numpy()
vdiv_out = df["vdiv_out"].apply(parse_vdiv).to_numpy()

x_all = df["vin_pp_exp"].to_numpy()
y_all = df["vout_pp_exp"].to_numpy()

# Errore di lettura / quantizzazione Vpp (0.1 div, fattore sqrt(1/3))
err_x_all = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_in
err_y_all = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_out

mask_lin = ~df["caso"].isin(["vtc_05", "vtc_12", "vtc_13", "vtc_14"]).to_numpy()
mask_sat = ~mask_lin

x_lin, y_lin = x_all[mask_lin], y_all[mask_lin]
ex_lin, ey_lin = err_x_all[mask_lin], err_y_all[mask_lin]

x_sat, y_sat = x_all[mask_sat], y_all[mask_sat]
ex_sat, ey_sat = err_x_all[mask_sat], err_y_all[mask_sat]


def retta_vtc(x, m, q):
  return m * x + q


pip_vtc = FitPipeline(
    model=retta_vtc,
    param_names=["m", "q"],
    p0=[4.48, 0.0],
    run_minos=True,
    verbose=True,
)
res_vtc = pip_vtc.fit(x_lin, y_lin, err_x=ex_lin, err_y=ey_lin, odr_lin_Newton=True)

m_fit = res_vtc["m"].valore
m_err = res_vtc["m"].err_hesse

v_sat_exp = float(np.mean(y_sat))
sigma_v_sat_exp = float(np.std(y_sat, ddof=1) / np.sqrt(len(y_sat)))

fig = plt.figure(figsize=FIG_SIZE)
gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
gs.update(hspace=0.0)

ax_main = fig.add_subplot(gs[0, 0])
ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

x_dense = np.linspace(0.0, 10.8, 400)
ax_main.plot(
    x_dense,
    retta_vtc(x_dense, *res_vtc.valori()),
    color="#1f77b4",
    lw=1.6,
    label=rf"Fit lineare ODR ($m = {fmt_val_err_1sig(m_fit, m_err).strip('$')}$)",
    zorder=2,
)

ax_main.axhline(
    v_sat_exp,
    color="#d62728",
    ls=":",
    lw=HLINE_WIDTH,
    label=rf"$V_{{\mathrm{{sat}}}}=$ (${fmt_val_err_1sig(v_sat_exp, sigma_v_sat_exp).strip('$')}$) V",
    zorder=1,
)

ax_main.errorbar(
    x_lin,
    y_lin,
    xerr=ex_lin,
    yerr=ey_lin,
    fmt="o",
    markersize=6,
    color="black",
    ecolor="black",
    elinewidth=1,
    capsize=3,
    capthick=1.0,
    label=r"Zona lineare ($N = 11$)",
    zorder=3,
)

ax_main.errorbar(
    x_sat,
    y_sat,
    xerr=ex_sat,
    yerr=ey_sat,
    fmt="s",
    markersize=6,
    color="#d62728",
    ecolor="#d62728",
    elinewidth=1.0,
    capsize=3,
    capthick=1.0,
    label=r"Saturazione (esclusi dal fit)",
    zorder=3,
)

ax_res.errorbar(
    x_lin,
    res_vtc.residui,
    yerr=res_vtc.sigma_tot,
    fmt="o",
    markersize=6,
    color="black",
    ecolor="black",
    elinewidth=1,
    capsize=3,
    capthick=1.0,
    zorder=3,
)
ax_res.axhline(0.0, color="#1f77b4", ls="--", lw=HLINE_WIDTH, zorder=2)

style_axis(ax_main)
style_axis(ax_res)
ax_main.tick_params(axis="x", labelbottom=False)

ax_main.set_xlim(-0.2, 10.8)
ax_main.set_ylim(-1.2, 34.5)  # margine superiore per dare respiro alla legenda in alto a sinistra
ax_main.yaxis.set_major_locator(ticker.MultipleLocator(5.0))

max_dev = np.max(np.abs(res_vtc.residui) + res_vtc.sigma_tot)
ax_res.set_ylim(-1.25 * max_dev, 1.25 * max_dev)
ax_res.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, symmetric=True, prune="both"))

ax_main.set_ylabel(r"$V_{pp,\mathrm{ out}}$ $[\mathrm{V}]$")
ax_res.set_ylabel(r"Residui $[\mathrm{V}]$")
ax_res.set_xlabel(r"$V_{\mathrm{in,pp}}$ $[\mathrm{V}]$")

make_legend(ax_main, loc="lower right", ncol=1)

fig.tight_layout(pad=0.25)
fig.savefig(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "PRESENTAZIONE/IMMAGINI/curva_vtc_fit_residui.pdf",
    format="pdf",
    bbox_inches="tight",
    pad_inches=0.02,
    dpi=300,
)
plt.show()