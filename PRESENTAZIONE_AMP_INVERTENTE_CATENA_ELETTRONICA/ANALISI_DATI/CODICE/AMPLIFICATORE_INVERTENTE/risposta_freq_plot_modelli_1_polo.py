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
LINE_WIDTH = 1.6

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
    core = f"{val:.1f}"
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
  """Applica tacche, griglia e spessore bordi coerente (asse X log, Y lineare)."""
  plot_typo.apply_academic_ticks_and_grid(
      ax, scale_x="log", scale_y="linear", **TICKS_KW
  )
  for spine in ax.spines.values():
    spine.set_linewidth(1.5)


def make_legend(ax: plt.Axes, loc: str = "lower left", ncol: int = 1) -> None:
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
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/ANALISI_DATI/SIMULAZIONI/sim_amp_inv_freq/risultati_sim_amp_inv_freq.csv"
)


def parse_vdiv(val: str) -> float:
  s = str(val).strip()
  return float(s[:-2]) * 1e-3 if s.endswith("mV") else float(s[:-1])


vpp_in_exp = 1.02
vdiv_in_exp = 0.2

freq_all = df["freq_hz"].to_numpy(dtype=float)
vout_all = df["vpp_out_exp"].to_numpy(dtype=float)
vdiv_out_all = df["v_div"].apply(parse_vdiv).to_numpy()
vdiv_in_all = np.ones_like(freq_all) * vdiv_in_exp
vin_all = np.ones_like(freq_all) * vpp_in_exp

# Guadagno e modulo in dB
H_all = vout_all / vin_all
y_all = 20.0 * np.log10(H_all)

# Errore di lettura / quantizzazione Vpp (0.1 div / sqrt(3)) propagato in dB
err_vin_all = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_in_all
err_vout_all = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_out_all
err_H_all = H_all * np.sqrt(
    (err_vin_all / vin_all) ** 2 + (err_vout_all / vout_all) ** 2
)
err_y_all = (20.0 / np.log(10.0)) * (err_H_all / H_all)

# Eventuale maschera punti validi
mask_valid = np.ones(len(freq_all), dtype=bool)
mask_excl = ~mask_valid

x_fit, y_fit = freq_all[mask_valid], y_all[mask_valid]
ey_fit = err_y_all[mask_valid]

x_excl, y_excl = freq_all[mask_excl], y_all[mask_excl]
ey_excl = err_y_all[mask_excl]

out_dir = (
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/PRESENTAZIONE/IMMAGINI"
)


def crea_grafico_bode(
    y_dense_curve, A0_ref, fH_val, res_obj, fit_label, output_path
):
  fig = plt.figure(figsize=FIG_SIZE)
  gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
  gs.update(hspace=0.0)

  ax_main = fig.add_subplot(gs[0, 0])
  ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

  x_min = 0.7 * np.min(freq_all)
  x_max = 1.4 * np.max(freq_all)
  x_dense = np.geomspace(x_min, x_max, 500)

  ax_main.plot(
      x_dense,
      y_dense_curve(x_dense),
      color="#1f77b4",
      lw=LINE_WIDTH,
      label=fit_label,
      zorder=2,
  )

  # Livello a -3 dB rispetto al guadagno a centro banda
  g_3db = 20.0 * np.log10(A0_ref) - 3.0103
  ax_main.axhline(
      g_3db,
      color="#d62728",
      ls=":",
      lw=LINE_WIDTH,
      label=rf"Soglia $-3\,\mathrm{{dB}}$ ($\approx {g_3db:.2f}\,\mathrm{{dB}}$)",
      zorder=1,
  )
  ax_main.axvline(
      fH_val, color="#d62728", ls="--", lw=LINE_WIDTH, alpha=0.8, zorder=1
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
      label=rf"$A\, [\mathrm{{dB}}]$ ($N={len(x_fit)}$)",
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
  y_min = np.floor(np.min(y_all) - 2.0)
  y_max = np.ceil(np.max(y_all) + 2.5)
  ax_main.set_ylim(y_min, y_max)
  ax_main.yaxis.set_major_locator(ticker.MultipleLocator(2.0))

  max_dev = np.max(np.abs(res_obj.residui) + res_obj.sigma_tot)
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


# ==============================================================================
# GRAFICO 1: METODO VINCOLATO (A0 fisso dalla VTC, solo f_H libero)
# ==============================================================================
A0_vtc = 4.4744


def modello_bode_1polo_vincolato(f, f_H):
  return 20.0 * np.log10(A0_vtc) - 10.0 * np.log10(1.0 + (f / f_H) ** 2)


pip_vincolato = FitPipeline(
    model=modello_bode_1polo_vincolato,
    param_names=["f_H"],
    p0=[478e3],
    limits={"f_H": (1.0e4, 5.0e6)},
    run_minos=True,
    verbose=True,
)
res_vincolato = pip_vincolato.fit(x_fit, y_fit, err_y=ey_fit)

fH_vinc = res_vincolato["f_H"].valore
fH_vinc_err = res_vincolato["f_H"].err_hesse

crea_grafico_bode(
    y_dense_curve=lambda x: modello_bode_1polo_vincolato(x, fH_vinc),
    A0_ref=A0_vtc,
    fH_val=fH_vinc,
    res_obj=res_vincolato,
    fit_label=(
        rf"Fit ($A_0 = {A0_vtc:.2f}$ fisso, "
        rf"$f_H = \left({fmt_val_err_1sig(fH_vinc / 1e3, fH_vinc_err / 1e3).strip('$')} \right)\,\mathrm{{kHz}}$)"
    ),
    output_path=f"{out_dir}/bode_modulo_fit_vincolato_residui.pdf",
)

# ==============================================================================
# GRAFICO 2: METODO A 2 PARAMETRI LIBERI (A0 e f_H liberi)
# ==============================================================================
def modello_bode_1polo_libero(f, A0, f_H):
  return 20.0 * np.log10(A0) - 10.0 * np.log10(1.0 + (f / f_H) ** 2)


pip_libero = FitPipeline(
    model=modello_bode_1polo_libero,
    param_names=["A0", "f_H"],
    p0=[4.48, 478e3],
    limits={"A0": (1.0, 10.0), "f_H": (1.0e2, 1.0e7)},
    run_minos=True,
    verbose=True,
)
res_libero = pip_libero.fit(x_fit, y_fit, err_y=ey_fit)

A0_lib = res_libero["A0"].valore
A0_lib_err = res_libero["A0"].err_hesse
fH_lib = res_libero["f_H"].valore
fH_lib_err = res_libero["f_H"].err_hesse

crea_grafico_bode(
    y_dense_curve=lambda x: modello_bode_1polo_libero(x, A0_lib, fH_lib),
    A0_ref=A0_lib,
    fH_val=fH_lib,
    res_obj=res_libero,
    fit_label=(
        rf"Fit ($A_0 = {fmt_val_err_1sig(A0_lib, A0_lib_err).strip('$')}$, "
        rf"$f_H = \left({fmt_val_err_1sig(fH_lib / 1e3, fH_lib_err / 1e3).strip('$')} \right)\,\mathrm{{kHz}}$)"
    ),
    output_path=f"{out_dir}/bode_modulo_fit_libero_residui.pdf",
)

plt.show()