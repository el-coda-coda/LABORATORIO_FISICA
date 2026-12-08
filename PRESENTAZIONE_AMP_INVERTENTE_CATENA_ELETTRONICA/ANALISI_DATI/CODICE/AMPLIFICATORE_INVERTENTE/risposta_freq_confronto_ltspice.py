from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec
from scipy.optimize import curve_fit
from scipy.stats import chi2
from LabPhysicsTools import plot_typo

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


def parse_vdiv(val: str) -> float:
  s = str(val).strip()
  return float(s[:-2]) * 1e-3 if s.endswith("mV") else float(s[:-1])


def modello_1polo_sim(
    f: np.ndarray | float, a0_sim: float, fH_sim: float
) -> np.ndarray | float:
  return 20.0 * np.log10(a0_sim) - 10.0 * np.log10(1.0 + (f / fH_sim) ** 2)


def main() -> None:
  plot_typo.setup_academic_style(**STYLE_KW)

  # ========= PARAMETRI FILE E COSTANTI =========
  cp_pf = 0.0  # deve corrispondere al cp_pf usato in sim_amp_inv_freq.py
  cp_tag = f"{cp_pf:g}pF".replace(".", "p")
  vdiv_in_exp = 0.2  # V/div canale IN
  # ============================================

  base_dir = Path(
      "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
      "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
  )
  csv_path = (
      base_dir
      / f"ANALISI_DATI/SIMULAZIONI/sim_amp_inv_freq_{cp_tag}/risultati_sim_amp_inv_freq_{cp_tag}.csv"
  )
  out_pdf = base_dir / f"PRESENTAZIONE/IMMAGINI/bode_modulo_confronto_sim_{cp_tag}.pdf"

  df = pd.read_csv(csv_path)
  df = df.sort_values("freq_hz", kind="mergesort").reset_index(drop=True)

  freq = df["freq_hz"].to_numpy(dtype=float)
  vin_exp = df["vin_pp_exp"].to_numpy(dtype=float)
  vout_exp = df["vpp_out_exp"].to_numpy(dtype=float)
  vdiv_out = df["v_div"].apply(parse_vdiv).to_numpy(dtype=float)
  vdiv_in = np.full_like(freq, vdiv_in_exp)

  # Guadagno sperimentale in dB e propagazione errore casuale (0.1 div / sqrt(3))
  H_exp = vout_exp / vin_exp
  y_exp = 20.0 * np.log10(H_exp)

  err_vin = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_in
  err_vout = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_out
  err_H = H_exp * np.sqrt((err_vin / vin_exp) ** 2 + (err_vout / vout_exp) ** 2)
  ey_exp = (20.0 / np.log(10.0)) * (err_H / H_exp)

  # Guadagno simulato in dB e modello a 1 polo aggiustato sui punti simulati
  y_sim = df["a_db_sim"].to_numpy(dtype=float)
  a0_init = float(10.0 ** (y_sim[0] / 20.0))
  popt_sim, _ = curve_fit(
      modello_1polo_sim,
      freq,
      y_sim,
      p0=[a0_init, 480e3],
      bounds=([0.1, 1e3], [100.0, 1e8]),
  )
  a0_sim_fit, fH_sim = float(popt_sim[0]), float(popt_sim[1])
  y_sim_1polo_nodes = modello_1polo_sim(freq, a0_sim_fit, fH_sim)
  max_diff_sim = float(np.max(np.abs(y_sim - y_sim_1polo_nodes)))
  g_3db_sim = 20.0 * np.log10(a0_sim_fit) - 3.0103

  # Residui e test chi2 rispetto ai punti simulati LTspice (0 parametri liberi -> ndof = N)
  residui = y_exp - y_sim
  sigma_res = ey_exp
  chi2_tot = float(np.sum((residui / sigma_res) ** 2))
  ndof = int(len(freq))
  p_val = float(chi2.sf(chi2_tot, df=ndof)) if ndof > 0 else float("nan")

  print(
      f"Fit 1 polo su simulazione: A0_sim = {a0_sim_fit:.4f}, "
      f"f_H_sim = {fH_sim / 1e3:.2f} kHz"
  )
  print(f"Scarto max |y_sim - 1polo_sim| sui nodi: {max_diff_sim:.4f} dB")
  print(
      f"Chi2 totale = {chi2_tot:.3f} / {ndof} ndof "
      f"(Chi2/ndof = {chi2_tot / ndof:.3f}, p = {p_val:.3g})"
  )

  fig = plt.figure(figsize=FIG_SIZE)
  gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
  gs.update(hspace=0.0)

  ax_main = fig.add_subplot(gs[0, 0])
  ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

  x_min = 0.7 * np.min(freq)
  x_max = 1.4 * np.max(freq)
  x_dense = np.geomspace(x_min, x_max, 500)

  # 1) Curva continua del modello a 1 polo fittato sulla simulazione
  ax_main.plot(
      x_dense,
      modello_1polo_sim(x_dense, a0_sim_fit, fH_sim),
      color="#1f77b4",
      lw=1.8,
      zorder=2,
  )

  # 2) Punti esatti in cui è stata calcolata la simulazione LTspice (in evidenza)
  ax_main.plot(
      freq,
      y_sim,
      linestyle="none",
      marker="s",
      markersize=7.5,
      markerfacecolor="#1f77b4",
      markeredgecolor="white",
      markeredgewidth=1.1,
      zorder=3,
  )

  # Voce combinata in legenda (linea continua + marker quadrato dei nodi simulati)
  ax_main.plot(
      [],
      [],
      color="#1f77b4",
      lw=1.8,
      marker="s",
      markersize=7.5,
      markerfacecolor="#1f77b4",
      markeredgecolor="white",
      markeredgewidth=1.1,
      label=rf"Simulazione LTspice ($C_p = {cp_pf:g}\,\mathrm{{pF}}$, fit 1 polo)",
  )

  ax_main.axhline(
      g_3db_sim,
      color="#d62728",
      ls=":",
      lw=LINE_WIDTH,
      label=rf"Soglia $-3\,\mathrm{{dB}}$ sim ($\approx {g_3db_sim:.2f}\,\mathrm{{dB}}$)",
      zorder=1,
  )
  ax_main.axvline(
      fH_sim, color="#d62728", ls="--", lw=LINE_WIDTH, alpha=0.8, zorder=1
  )

  ax_main.errorbar(
      freq,
      y_exp,
      yerr=ey_exp,
      fmt="o",
      markersize=6,
      color="black",
      ecolor="black",
      elinewidth=1.0,
      capsize=3.0,
      capthick=1.0,
      label=rf"$A\, [\mathrm{{dB}}]$ exp ($N = {ndof}$)",
      zorder=4,
  )

  ax_res.errorbar(
      freq,
      residui,
      yerr=sigma_res,
      fmt="o",
      markersize=6,
      color="black",
      ecolor="black",
      elinewidth=1.0,
      capsize=3.0,
      capthick=1.0,
      label=rf"$\chi^2 / \mathrm{{ndof}} = {chi2_tot:.2f} / {ndof}$",
      zorder=3,
  )
  ax_res.axhline(0.0, color="#1f77b4", ls="--", lw=LINE_WIDTH, zorder=2)

  style_axis(ax_main)
  style_axis(ax_res)
  ax_main.tick_params(axis="x", labelbottom=False)

  ax_main.set_xlim(x_min, x_max)

  y_all = np.concatenate([y_exp, y_sim])
  y_min = np.floor(np.min(y_all) - 2.0)
  y_max = np.ceil(np.max(y_all) + 2.5)
  ax_main.set_ylim(y_min, y_max)
  ax_main.yaxis.set_major_locator(ticker.MultipleLocator(2.0))

  max_dev = float(np.max(np.abs(residui) + sigma_res))
  ax_res.set_ylim(-1.25 * max_dev, 1.25 * max_dev)
  ax_res.yaxis.set_major_locator(
      ticker.MaxNLocator(nbins=3, symmetric=True, prune="both")
  )

  ax_main.set_ylabel(r"$|H(f)|$ $[\mathrm{dB}]$")
  ax_res.set_ylabel(r"Residui $[\mathrm{dB}]$")
  ax_res.set_xlabel(r"Frequenza $f$ $[\mathrm{Hz}]$")

  make_legend(ax_main, loc="lower left", ncol=1)

  fig.tight_layout(pad=0.25)
  out_pdf.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(
      out_pdf,
      format="pdf",
      bbox_inches="tight",
      pad_inches=0.02,
      dpi=300,
  )
  plt.show()


if __name__ == "__main__":
  main()