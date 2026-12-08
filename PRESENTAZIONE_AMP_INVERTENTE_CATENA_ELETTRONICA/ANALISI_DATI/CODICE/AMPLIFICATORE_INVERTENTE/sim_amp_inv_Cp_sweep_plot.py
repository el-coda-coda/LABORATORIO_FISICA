from pathlib import Path
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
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
  """Applica tacche, griglia e spessore bordi coerente (asse X/Y lineare)."""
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


# ================= CONFIGURAZIONE PERCORSI =================
csv_path = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "ANALISI_DATI/SIMULAZIONI/sim_amp_inv_sweep_cp_478kHz/"
    "risultati_sim_amp_inv_sweep_cp_478kHz.csv"
)

out_img_dir = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "PRESENTAZIONE/IMMAGINI"
)
pdf_path = out_img_dir / "sweep_cp_amplificazione_478kHz.pdf"
# ==========================================================


def main() -> None:
  plot_typo.setup_academic_style(**STYLE_KW)
  out_img_dir.mkdir(parents=True, exist_ok=True)

  df = pd.read_csv(csv_path).sort_values("cp_pf", kind="mergesort").reset_index(
      drop=True
  )

  cp = df["cp_pf"].to_numpy(dtype=float)
  a_db_sim = df["a_db_sim"].to_numpy(dtype=float)
  a_db_exp = float(df["a_db_exp"].iloc[0])
  freq_khz = float(df["freq_khz"].iloc[0])

  # Incertezza sperimentale su A_dB (1/20 div uniforme + 3.2% scala uniforme su V_in e V_out)
  vpp_in = float(df["vin_pp_exp"].iloc[0])
  vpp_out = float(df["vpp_out_exp"].iloc[0])
  vdiv_in, vdiv_out = 0.2, 0.5
  sig_cas_in = (vdiv_in / 20.0) / np.sqrt(12.0)
  sig_cas_out = (vdiv_out / 20.0) / np.sqrt(12.0)
  sig_sis_rel = 0.032 / np.sqrt(3.0)

  sig_rel_tot = np.sqrt(
      (sig_cas_in / vpp_in) ** 2
      + (sig_cas_out / vpp_out) ** 2
      + 2.0 * sig_sis_rel**2
  )
  err_a_db_exp = (20.0 / np.log(10.0)) * sig_rel_tot

  res_db = a_db_sim - a_db_exp

  fig = plt.figure(figsize=FIG_SIZE)
  gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
  gs.update(hspace=0.0)

  ax_main = fig.add_subplot(gs[0, 0])
  ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

  # Curva simulata vs riferimento sperimentale
  ax_main.plot(
      cp,
      a_db_sim,
      marker="o",
      color="#1f77b4",
      lw=1.8,
      markersize=6,
      label=rf"Simulazione LTspice ($f = {freq_khz:.0f}\,\mathrm{{kHz}}$)",
      zorder=2,
  )
  ax_main.axhline(
      a_db_exp,
      color="#b30000",
      ls="--",
      lw=LINE_WIDTH,
      label=(
          rf"Misura exp ($|A_{{\mathrm{{exp}}}}| = {a_db_exp:.1f} \pm "
          rf"{err_a_db_exp:.1f}\,\mathrm{{dB}}$)"
      ),
      zorder=1,
  )
  ax_main.axhspan(
      a_db_exp - err_a_db_exp,
      a_db_exp + err_a_db_exp,
      color="#b30000",
      alpha=0.14,
      zorder=0,
  )

  # Pannello inferiore: scarto Sim - Exp [dB]
  ax_res.plot(
      cp,
      res_db,
      marker="o",
      color="#1f77b4",
      lw=1.8,
      markersize=6,
      zorder=3,
  )
  ax_res.axhline(0.0, color="#b30000", ls="--", lw=LINE_WIDTH, zorder=2)
  ax_res.axhspan(
      -err_a_db_exp,
      err_a_db_exp,
      color="#b30000",
      alpha=0.14,
      zorder=1,
  )

  style_axis(ax_main)
  style_axis(ax_res)
  ax_main.tick_params(axis="x", labelbottom=False)

  x_pad = 0.04 * float(cp.max() - cp.min())
  ax_main.set_xlim(float(cp.min()) - x_pad, float(cp.max()) + x_pad)
  ax_main.set_ylim(9.0, 12.6)
  ax_main.yaxis.set_major_locator(ticker.MultipleLocator(0.5))

  y_res_max = max(0.5, 1.15 * float(np.max(np.abs(res_db))))
  ax_res.set_ylim(-0.4, y_res_max)
  ax_res.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, prune="upper"))

  ax_main.set_ylabel(r"Amplificazione $|A|$ $[\mathrm{dB}]$")
  ax_res.set_ylabel(r"$A_{\mathrm{sim}} - A_{\mathrm{exp}}$ $[\mathrm{dB}]$")
  ax_res.set_xlabel(r"Capacità parassita $C_p$ $[\mathrm{pF}]$")

  make_legend(ax_main, loc="lower right", ncol=1)

  # Nasconde la prima etichetta inferiore di ax_main (9.0) per evitare collisioni sul bordo
  fig.canvas.draw()
  for tick in ax_main.yaxis.get_major_ticks():
    if np.isclose(tick.get_loc(), 9.0):
      tick.label1.set_visible(False)

  fig.tight_layout(pad=0.25)
  fig.savefig(
      pdf_path,
      format="pdf",
      bbox_inches="tight",
      pad_inches=0.02,
      dpi=300,
  )
  print(f"[OK] Grafico salvato in: {pdf_path}")
  plt.show()


if __name__ == "__main__":
  main()