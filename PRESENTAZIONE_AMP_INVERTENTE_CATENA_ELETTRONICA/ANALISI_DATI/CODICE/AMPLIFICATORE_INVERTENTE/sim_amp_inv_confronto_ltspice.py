from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec
from scipy.stats import chi2
from LabPhysicsTools import plot_typo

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


def style_axis(ax: plt.Axes) -> None:
  """Applica tacche, griglia e spessore bordi coerente."""
  plot_typo.apply_academic_ticks_and_grid(
      ax, scale_x="linear", scale_y="linear", **TICKS_KW
  )
  for spine in ax.spines.values():
    spine.set_linewidth(1.5)


def make_legend(ax: plt.Axes, loc: str = "lower right", ncol: int = 1) -> None:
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


def main() -> None:
  plot_typo.setup_academic_style(**STYLE_KW)

  base_dir = Path(
      "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
      "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
  )
  csv_path = (
      base_dir
      / "ANALISI_DATI/SIMULAZIONI/sim_amp_inv_vtc/risultati_sim_amp_inv_vtc.csv"
  )
  out_pdf = base_dir / "PRESENTAZIONE/IMMAGINI/curva_vtc_confronto_sim.pdf"

  df = pd.read_csv(csv_path)
  df = df.sort_values("vin_pp_exp", kind="mergesort").reset_index(drop=True)

  vdiv_in = df["vdiv_in"].apply(parse_vdiv).to_numpy(dtype=float)
  vdiv_out = df["vdiv_out"].apply(parse_vdiv).to_numpy(dtype=float)

  x_exp = df["vin_pp_exp"].to_numpy(dtype=float)
  y_exp = df["vout_pp_exp"].to_numpy(dtype=float)
  x_sim = (
      df["v1_pp_sim"].to_numpy(dtype=float)
      if "v1_pp_sim" in df.columns
      else x_exp.copy()
  )
  y_sim = df["v2_pp_sim"].to_numpy(dtype=float)

  # Errore casuale di lettura / quantizzazione Vpp (0.1 div, fattore 1/sqrt(3))
  ex_exp = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_in
  ey_exp = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_out

  # Stessi casi di saturazione usati nell'analisi VTC
  sat_cases = {"vtc_05", "vtc_12", "vtc_13", "vtc_14"}
  is_sat = df["caso"].isin(sat_cases).to_numpy()
  is_lin = ~is_sat

  # 1) Zona lineare: retta di simulazione fittata sui punti simulati in zona lineare
  m_sim, q_sim = np.polyfit(x_sim[is_lin], y_sim[is_lin], deg=1)
  y_sim_lin_pred = m_sim * x_exp[is_lin] + q_sim
  res_lin = y_exp[is_lin] - y_sim_lin_pred
  sig_lin = np.sqrt(ey_exp[is_lin] ** 2 + (m_sim * ex_exp[is_lin]) ** 2)
  chi2_lin = float(np.sum((res_lin / sig_lin) ** 2))

  # 2) Zona di saturazione: livello di saturazione simulato (media dei punti in saturazione)
  v_sat_sim = float(np.mean(y_sim[is_sat])) if np.any(is_sat) else float("nan")
  res_sat = y_exp[is_sat] - v_sat_sim
  sig_sat = ey_exp[is_sat]
  chi2_sat = float(np.sum((res_sat / sig_sat) ** 2)) if np.any(is_sat) else 0.0

  # Residui e sigma per tutti i punti (per il pannello inferiore)
  residui = np.empty_like(y_exp)
  sigma_res = np.empty_like(y_exp)
  residui[is_lin] = res_lin
  sigma_res[is_lin] = sig_lin
  residui[is_sat] = res_sat
  sigma_res[is_sat] = sig_sat

  chi2_tot = chi2_lin + chi2_sat
  ndof = int(np.sum(is_lin) + np.sum(is_sat))
  p_val = float(chi2.sf(chi2_tot, df=ndof)) if ndof > 0 else float("nan")

  print(f"Pendenza simulata zona lineare: m_sim = {m_sim:.5f}, q_sim = {q_sim:+.5f} V")
  print(f"Livello saturazione simulato:   V_sat_sim = {v_sat_sim:.4f} V")
  print(
      f"Chi2 lineare    = {chi2_lin:.3f} (N_lin = {int(np.sum(is_lin))})\n"
      f"Chi2 saturazione = {chi2_sat:.3f} (N_sat = {int(np.sum(is_sat))})\n"
      f"Chi2 totale     = {chi2_tot:.3f} / {ndof} ndof (Chi2/ndof = {chi2_tot/ndof:.3f}, p = {p_val:.3g})"
  )

  fig = plt.figure(figsize=FIG_SIZE)
  gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
  gs.update(hspace=0.0)

  ax_main = fig.add_subplot(gs[0, 0])
  ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

  order_sim = np.argsort(x_sim)
  ax_main.plot(
      x_sim[order_sim],
      y_sim[order_sim],
      color="#1f77b4",
      marker="s",
      markersize=6,
      lw=1.8,
      label=r"Simulazione LTspice ($C_p = 0\,\mathrm{pF}$)",
      zorder=2,
  )

  ax_main.errorbar(
      x_exp[is_lin],
      y_exp[is_lin],
      xerr=ex_exp[is_lin],
      yerr=ey_exp[is_lin],
      fmt="o",
      markersize=6,
      color="black",
      ecolor="black",
      elinewidth=1.0,
      capsize=3,
      capthick=1.0,
      label=rf"Zona lineare exp ($N = {int(np.sum(is_lin))}$)",
      zorder=3,
  )

  ax_main.errorbar(
      x_exp[is_sat],
      y_exp[is_sat],
      xerr=ex_exp[is_sat],
      yerr=ey_exp[is_sat],
      fmt="s",
      markersize=6,
      color="#d62728",
      ecolor="#d62728",
      elinewidth=1.0,
      capsize=3,
      capthick=1.0,
      label=rf"Saturazione exp ($N = {int(np.sum(is_sat))}$)",
      zorder=3,
  )

  ax_res.errorbar(
      x_exp[is_lin],
      residui[is_lin],
      yerr=sigma_res[is_lin],
      fmt="o",
      markersize=6,
      color="black",
      ecolor="black",
      elinewidth=1.0,
      capsize=3,
      capthick=1.0,
      label=rf"$\chi^2 / \mathrm{{ndof}} = {chi2_tot:.2f} / {ndof}$",
      zorder=3,
  )
  ax_res.errorbar(
      x_exp[is_sat],
      residui[is_sat],
      yerr=sigma_res[is_sat],
      fmt="s",
      markersize=6,
      color="#d62728",
      ecolor="#d62728",
      elinewidth=1.0,
      capsize=3,
      capthick=1.0,
      zorder=3,
  )
  ax_res.axhline(0.0, color="#1f77b4", ls="--", lw=HLINE_WIDTH, zorder=2)

  style_axis(ax_main)
  style_axis(ax_res)
  ax_main.tick_params(axis="x", labelbottom=False)

  ax_main.set_xlim(-0.2, 10.8)
  ax_main.set_ylim(-1.2, 34.5)
  ax_main.yaxis.set_major_locator(ticker.MultipleLocator(5.0))

  max_dev = float(np.max(np.abs(residui) + sigma_res))
  ax_res.set_ylim(-1.25 * max_dev, 1.25 * max_dev)
  ax_res.yaxis.set_major_locator(
      ticker.MaxNLocator(nbins=3, symmetric=True, prune="both")
  )

  ax_main.set_ylabel(r"$V_{\mathrm{pp,out}}$ $[\mathrm{V}]$")
  ax_res.set_ylabel(r"Residui $[\mathrm{V}]$")
  ax_res.set_xlabel(r"$V_{\mathrm{pp,in}}$ $[\mathrm{V}]$")

  make_legend(ax_main, loc="lower right", ncol=1)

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