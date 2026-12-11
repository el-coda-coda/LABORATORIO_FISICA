from pathlib import Path
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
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


def freq_3db_2poli(fp1: float, fp2: float) -> float:
  """Frequenza esatta a -3 dB di una cascata a 2 poli reali."""
  s = fp1**2 + fp2**2
  p = (fp1**2) * (fp2**2)
  return float(np.sqrt(0.5 * (-s + np.sqrt(s**2 + 4.0 * p))))


def main() -> None:
  plot_typo.setup_academic_style(**STYLE_KW)

  base_dir = Path(
      "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
      "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
  )
  csv_path = (
      base_dir
      / "ANALISI_DATI/SIMULAZIONI/sim_amp_inv_freq/risultati_sim_amp_inv_freq.csv"
  )
  out_dir = base_dir / "PRESENTAZIONE/IMMAGINI"
  out_dir.mkdir(parents=True, exist_ok=True)

  df = pd.read_csv(csv_path)
  df = df.sort_values("freq_hz", kind="mergesort").reset_index(drop=True)

  vpp_in_exp = 1.02
  vdiv_in_exp = 0.2

  freq_all = df["freq_hz"].to_numpy(dtype=float)
  vout_all = df["vpp_out_exp"].to_numpy(dtype=float)
  vdiv_out_all = df["v_div"].apply(parse_vdiv).to_numpy(dtype=float)
  vdiv_in_all = np.full_like(freq_all, vdiv_in_exp)
  vin_all = np.full_like(freq_all, vpp_in_exp)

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

  mask_valid = np.ones(len(freq_all), dtype=bool)
  mask_excl = ~mask_valid

  x_fit, y_fit = freq_all[mask_valid], y_all[mask_valid]
  ey_fit = err_y_all[mask_valid]

  x_excl, y_excl = freq_all[mask_excl], y_all[mask_excl]
  ey_excl = err_y_all[mask_excl]

  def crea_grafico_bode(
      y_dense_curve,
      A0_ref: float,
      f3db_val: float,
      fp1_val: float,
      fp2_val: float,
      res_obj,
      fit_label: str,
      output_path: Path,
  ) -> None:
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
        lw=1.8,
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
        f3db_val, color="#d62728", ls="--", lw=LINE_WIDTH, alpha=0.8, zorder=1
    )
    if x_min <= fp1_val <= x_max:
      ax_main.axvline(
          fp1_val,
          color="#9467bd",
          ls="--",
          lw=LINE_WIDTH,
          alpha=0.8,
          label=rf"Primo polo $f_{{p1}} = {fp1_val/1e3:.0f}\,\mathrm{{kHz}}$",
          zorder=1,
      )
    if x_min <= fp2_val <= x_max:
      ax_main.axvline(
          fp2_val,
          color="#2ca02c",
          ls="-.",
          lw=LINE_WIDTH,
          alpha=0.8,
          label=rf"Secondo polo $f_{{p2}} = {fp2_val/1e3:.0f}\,\mathrm{{kHz}}$",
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
        label=rf"Dati sperimentali ($N={len(x_fit)}$)",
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

    chi2_val = float(np.sum((res_obj.residui / res_obj.sigma_tot) ** 2))
    ndof_val = int(res_obj.dof)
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
        label=rf"$\chi^2 / \mathrm{{ndof}} = {chi2_val:.2f} / {ndof_val}$",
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

  # ============================================================================
  # GRAFICO 1: METODO VINCOLATO (A0 fisso dalla VTC, f_p1 e f_p2 liberi)
  # ============================================================================
  A0_vtc = 4.4744

  def modello_bode_2poli_vincolato(f, f_p1, f_p2):
    return (
        20.0 * np.log10(A0_vtc)
        - 10.0 * np.log10(1.0 + (f / f_p1) ** 2)
        - 10.0 * np.log10(1.0 + (f / f_p2) ** 2)
    )

  pip_vincolato = FitPipeline(
      model=modello_bode_2poli_vincolato,
      param_names=["f_p1", "f_p2"],
      p0=[520e3, 1.3e6],
      limits={
          "f_p1": (5.0e4, 5.0e7),
          "f_p2": (5.0e4, 5.0e7),
      },
      run_minos=True,
      verbose=True,
  )
  res_vincolato = pip_vincolato.fit(x_fit, y_fit, err_y=ey_fit)

  fp1_vinc = res_vincolato["f_p1"].valore
  fp1_vinc_err = res_vincolato["f_p1"].err_hesse
  fp2_vinc = res_vincolato["f_p2"].valore
  fp2_vinc_err = res_vincolato["f_p2"].err_hesse
  f3db_vinc = freq_3db_2poli(fp1_vinc, fp2_vinc)

  crea_grafico_bode(
      y_dense_curve=lambda x: modello_bode_2poli_vincolato(
          x, fp1_vinc, fp2_vinc
      ),
      A0_ref=A0_vtc,
      f3db_val=f3db_vinc,
      fp1_val=fp1_vinc,
      fp2_val=fp2_vinc,
      res_obj=res_vincolato,
      fit_label=(
          rf"Fit 2 poli ($A_0 = {A0_vtc:.2f}$ fisso, "
          rf"$f_{{p1}} = {fp1_vinc/1e3:.0f} \pm {fp1_vinc_err/1e3:.0f}\,\mathrm{{kHz}}$, "
          rf"$f_{{p2}} = {fp2_vinc/1e3:.0f} \pm {fp2_vinc_err/1e3:.0f}\,\mathrm{{kHz}}$)"
      ),
      output_path=out_dir / "bode_modulo_fit_2poli_vincolato_residui.pdf",
  )

  # ============================================================================
  # GRAFICO 2: METODO A 3 PARAMETRI LIBERI (A0, f_p1 e f_p2 liberi)
  # ============================================================================
  def modello_bode_2poli_libero(f, A0, f_p1, f_p2):
    return (
        20.0 * np.log10(A0)
        - 10.0 * np.log10(1.0 + (f / f_p1) ** 2)
        - 10.0 * np.log10(1.0 + (f / f_p2) ** 2)
    )

  pip_libero = FitPipeline(
      model=modello_bode_2poli_libero,
      param_names=["A0", "f_p1", "f_p2"],
      p0=[4.48, 520e3, 1.3e6],
      limits={
          "A0": (1.0, 10.0),
          "f_p1": (5.0e4, 5.0e7),
          "f_p2": (5.0e4, 5.0e7),
      },
      run_minos=True,
      verbose=True,
  )
  res_libero = pip_libero.fit(x_fit, y_fit, err_y=ey_fit)

  A0_lib = res_libero["A0"].valore
  fp1_lib = res_libero["f_p1"].valore
  fp1_lib_err = res_libero["f_p1"].err_hesse
  fp2_lib = res_libero["f_p2"].valore
  fp2_lib_err = res_libero["f_p2"].err_hesse
  f3db_lib = freq_3db_2poli(fp1_lib, fp2_lib)

  crea_grafico_bode(
      y_dense_curve=lambda x: modello_bode_2poli_libero(
          x, A0_lib, fp1_lib, fp2_lib
      ),
      A0_ref=A0_lib,
      f3db_val=f3db_lib,
      fp1_val=fp1_lib,
      fp2_val=fp2_lib,
      res_obj=res_libero,
      fit_label=(
          rf"Fit 2 poli ($A_0 = {A0_lib:.2f}$, "
          rf"$f_{{p1}} = {fp1_lib/1e3:.0f} \pm {fp1_lib_err/1e3:.0f}\,\mathrm{{kHz}}$, "
          rf"$f_{{p2}} = {fp2_lib/1e3:.0f} \pm {fp2_lib_err/1e3:.0f}\,\mathrm{{kHz}}$)"
      ),
      output_path=out_dir / "bode_modulo_fit_2poli_libero_residui.pdf",
  )

  # ============================================================================
  # GRAFICO 3: METODO RIPARAMETRIZZATO ORTOGONALE (A0, f0 = sqrt(fp1*fp2), r)
  # ============================================================================
  def modello_bode_2poli_ortogonale(f, A0, f_0, r):
    f_p1 = f_0 / np.sqrt(r)
    f_p2 = f_0 * np.sqrt(r)
    return (
        20.0 * np.log10(A0)
        - 10.0 * np.log10(1.0 + (f / f_p1) ** 2)
        - 10.0 * np.log10(1.0 + (f / f_p2) ** 2)
    )

  f0_init = float(np.sqrt(fp1_lib * fp2_lib))
  r_init = float(max(fp1_lib, fp2_lib) / min(fp1_lib, fp2_lib))

  pip_orth = FitPipeline(
      model=modello_bode_2poli_ortogonale,
      param_names=["A0", "f_0", "r"],
      p0=[A0_lib, f0_init, r_init],
      limits={
          "A0": (1.0, 10.0),
          "f_0": (5.0e4, 5.0e7),
          "r": (1.0, 50.0),
      },
      run_minos=True,
      verbose=True,
  )
  res_orth = pip_orth.fit(x_fit, y_fit, err_y=ey_fit)

  A0_orth = float(res_orth["A0"].valore)
  f0_orth = float(res_orth["f_0"].valore)
  f0_orth_err = float(res_orth["f_0"].err_hesse)
  r_orth = float(res_orth["r"].valore)
  r_orth_err = float(res_orth["r"].err_hesse)

  fp1_orth = float(f0_orth / np.sqrt(r_orth))
  fp2_orth = float(f0_orth * np.sqrt(r_orth))
  f3db_orth = freq_3db_2poli(fp1_orth, fp2_orth)

  crea_grafico_bode(
      y_dense_curve=lambda x: modello_bode_2poli_ortogonale(
          x, A0_orth, f0_orth, r_orth
      ),
      A0_ref=A0_orth,
      f3db_val=f3db_orth,
      fp1_val=fp1_orth,
      fp2_val=fp2_orth,
      res_obj=res_orth,
      fit_label=(
          rf"Fit 2 poli ($f_0 = {f0_orth/1e3:.0f} \pm {f0_orth_err/1e3:.0f}\,\mathrm{{kHz}}$, "
          rf"$r = {r_orth:.1f} \pm {r_orth_err:.1f}$)"
      ),
      output_path=out_dir / "bode_modulo_fit_2poli_ortogonale_residui.pdf",
  )

  plt.show()


if __name__ == "__main__":
  main()