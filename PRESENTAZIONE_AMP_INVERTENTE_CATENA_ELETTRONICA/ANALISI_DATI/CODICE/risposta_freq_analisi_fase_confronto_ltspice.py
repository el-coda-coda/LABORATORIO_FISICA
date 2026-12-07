import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec
from LabPhysicsTools import FitPipeline, plot_typo

plot_typo.setup_academic_style()

# ================= CONFIGURAZIONE PERCORSI E Cp =================
cp_pf = 0.0  # capacità parassita in pF coerente con {Cp} della simulazione
cp_tag = f"{cp_pf:g}pF".replace(".", "p")
sim_tag = f"sim_2polo_478kHz_OpAmp3_{cp_tag}"

data_dir = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "MISURE_UTILI_AMP_INV/ALL0031"
)
exp_wave_path = data_dir / "waveforms.csv"
meta_path = data_dir / "metadata.json"

sim_base_dir = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "ANALISI_DATI/SIMULAZIONI"
)
synced_wave_path = sim_base_dir / sim_tag / f"{sim_tag}_synced.csv"

out_img_dir = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "PRESENTAZIONE/IMMAGINI"
)
out_img_dir.mkdir(parents=True, exist_ok=True)

# Modello fisico di risoluzione verticale:
# - "step_20div": minima lettura / suddivisione di 1/20 di divisione (uniforme -> / sqrt(12))
# - "adc_8bit": 8 bit (256 livelli) sull'escursione verticale di 8 divisioni (uniforme -> / sqrt(12))
metodo_risoluzione = "adc_8bit"  # "step_20div" oppure "adc_8bit"
# ================================================================


def sigma_da_scala(vdiv: float, mode: str) -> float:
  """Incertezza casuale su singolo campione a partire dalla portata V/div."""
  if mode == "step_20div":
    passo = vdiv / 20.0
  elif mode == "adc_8bit":
    passo = (8.0 * vdiv) / 256.0
  else:
    raise ValueError(f"Modalità di risoluzione non riconosciuta: {mode}")
  return passo / np.sqrt(12.0)


def modello_sinusoide(
    t_s: np.ndarray, A: float, freq: float, phi: float, offset: float
) -> np.ndarray:
  return A * np.sin(2.0 * np.pi * freq * t_s + phi) + offset


def analizza_fase_e_plot(
    titolo_blocco: str,
    t: np.ndarray,
    v_in: np.ndarray,
    v_out: np.ndarray,
    sigma_in_val: float,
    sigma_out_val: float,
    label_in: str,
    label_out: str,
    pdf_path: Path,
    f_hint: float = 478e3,
) -> dict[str, float]:
  """Esegue il fit sinusoidale sui due canali, calcola fase/guadagno e salva il grafico."""
  sigma_v1 = np.full_like(v_in, sigma_in_val, dtype=float)
  sigma_v2 = np.full_like(v_out, sigma_out_val, dtype=float)

  f_min = 0.7 * f_hint
  f_max = 1.3 * f_hint
  amp1_0 = max(0.5 * (np.max(v_in) - np.min(v_in)), 0.05)
  amp2_0 = max(0.5 * (np.max(v_out) - np.min(v_out)), 0.05)
  amp1_max = max(2.5 * amp1_0, 1.0)
  amp2_max = max(2.5 * amp2_0, 5.0)

  pip_ch1 = FitPipeline(
      model=modello_sinusoide,
      param_names=["A", "freq", "phi", "offset"],
      p0=[amp1_0, f_hint, 0.0, float(np.mean(v_in))],
      limits={
          "A": (1e-3, amp1_max),
          "freq": (f_min, f_max),
          "phi": (-2.0 * np.pi, 2.0 * np.pi),
          "offset": (-5.0, 5.0),
      },
      run_minos=True,
      verbose=True,
  )
  res_ch1 = pip_ch1.fit(t, v_in, err_y=sigma_v1)

  pip_ch2 = FitPipeline(
      model=modello_sinusoide,
      param_names=["A", "freq", "phi", "offset"],
      p0=[amp2_0, f_hint, np.pi / 2.0, float(np.mean(v_out))],
      limits={
          "A": (1e-3, amp2_max),
          "freq": (f_min, f_max),
          "phi": (-2.0 * np.pi, 2.0 * np.pi),
          "offset": (-5.0, 5.0),
      },
      run_minos=True,
      verbose=True,
  )
  res_ch2 = pip_ch2.fit(t, v_out, err_y=sigma_v2)

  A1, f1, phi1, _ = res_ch1.valori()
  A2, f2, phi2, _ = res_ch2.valori()
  err_A1 = res_ch1["A"].err_hesse
  err_A2 = res_ch2["A"].err_hesse
  err_phi1 = res_ch1["phi"].err_hesse
  err_phi2 = res_ch2["phi"].err_hesse

  if A1 < 0:
    A1 = -A1
    phi1 += np.pi
  if A2 < 0:
    A2 = -A2
    phi2 += np.pi

  # Differenza di fase (OUT rispetto a IN) in [0, 360) deg
  dphi_rad = (phi2 - phi1) % (2.0 * np.pi)
  dphi_deg = float(np.degrees(dphi_rad))
  err_dphi_deg = float(np.degrees(np.sqrt(err_phi1**2 + err_phi2**2)))

  # Ritardo rispetto all'inversione ideale (+180 deg) in (-180, 180] deg
  lag_deg = dphi_deg - 180.0
  if lag_deg > 180.0:
    lag_deg -= 360.0
  elif lag_deg <= -180.0:
    lag_deg += 360.0

  f_media = float(0.5 * (f1 + f2))
  gain_fit = float(A2 / A1)
  err_gain_cas = float(
      gain_fit * np.sqrt((err_A1 / A1) ** 2 + (err_A2 / A2) ** 2)
  )
  gain_db = float(20.0 * np.log10(gain_fit))

  print(
      "\n==========================================================================="
  )
  print(
      f"ANALISI FASE — {titolo_blocco} (Cp = {cp_pf:g} pF, f ="
      f" {f_media/1e3:.3f} kHz)"
  )
  print(
      "==========================================================================="
  )
  print(
      f"IN : sigma_y = {sigma_in_val*1e3:.3f} mV | chi2/dof ="
      f" {res_ch1.chi2_rid:.3f}"
  )
  print(
      f"OUT: sigma_y = {sigma_out_val*1e3:.3f} mV | chi2/dof ="
      f" {res_ch2.chi2_rid:.3f}"
  )
  print(
      f"V_in,pp (fit)  = {2*A1:.4f} +/- {2*err_A1:.4f} V | V_out,pp (fit) ="
      f" {2*A2:.4f} +/- {2*err_A2:.4f} V"
  )
  print(
      f"Guadagno |H|   = {gain_fit:.4f} +/- {err_gain_cas:.4f}"
      f" ({gain_db:.2f} dB)"
  )
  print(
      f"Sfasamento totale (OUT - IN)       = {dphi_deg:.3f} +/-"
      f" {err_dphi_deg:.3f} deg (atteso 1 polo: 135.0 deg)"
  )
  print(
      f"Ritardo oltre inversione (180 deg) = {lag_deg:.3f} +/-"
      f" {err_dphi_deg:.3f} deg (atteso 1 polo: -45.0 deg)"
  )
  print(
      "==========================================================================="
  )

  # Grafico forme d'onda + residui normalizzati
  fig = plt.figure(figsize=(6.8, 5.4))
  gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
  gs.update(hspace=0.0)

  ax_main = fig.add_subplot(gs[0, 0])
  ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

  t_us = t * 1e6
  t_dense = np.linspace(t.min(), t.max(), 2000)
  t_dense_us = t_dense * 1e6

  ax_main.plot(
      t_us,
      v_in,
      ".",
      markersize=1.8,
      color="#d99b00",
      alpha=0.45,
      label=label_in,
  )
  ax_main.plot(
      t_us,
      v_out,
      ".",
      markersize=1.8,
      color="#1f77b4",
      alpha=0.45,
      label=label_out,
  )
  ax_main.plot(
      t_dense_us,
      modello_sinusoide(t_dense, *res_ch1.valori()),
      color="#b37400",
      lw=1.4,
      label=rf"Fit IN ($V_{{\mathrm{{pp}}}} = {2*A1:.3f}\,\mathrm{{V}}$)",
  )
  ax_main.plot(
      t_dense_us,
      modello_sinusoide(t_dense, *res_ch2.valori()),
      color="#0b4f8a",
      lw=1.4,
      label=(
          rf"Fit OUT ($V_{{\mathrm{{pp}}}} = {2*A2:.3f}\,\mathrm{{V}}$, "
          rf"$\Delta\phi = {dphi_deg:.1f}^\circ$)"
      ),
  )

  # Evidenziazione ritardo temporale tra picco di OUT e picco successivo di IN
  t_pk2 = (np.pi / 2.0 - phi2) / (2.0 * np.pi * f2)
  while t_pk2 < t.min() + 0.1 * (t.max() - t.min()):
    t_pk2 += 1.0 / f2
  t_pk1 = (np.pi / 2.0 - phi1) / (2.0 * np.pi * f1)
  while t_pk1 < t_pk2:
    t_pk1 += 1.0 / f1

  y_top_annot = max(float(np.max(v_in)), float(np.max(v_out))) * 1.05
  if t_pk1 <= t.max():
    dt_ns = (t_pk1 - t_pk2) * 1e9
    ax_main.axvline(t_pk2 * 1e6, color="#0b4f8a", ls=":", lw=1.0)
    ax_main.axvline(t_pk1 * 1e6, color="#b37400", ls=":", lw=1.0)
    ax_main.annotate(
        "",
        xy=(t_pk1 * 1e6, y_top_annot),
        xytext=(t_pk2 * 1e6, y_top_annot),
        arrowprops=dict(arrowstyle="<->", color="black", lw=1.0),
    )
    ax_main.text(
        0.5 * (t_pk1 + t_pk2) * 1e6,
        y_top_annot + 0.06,
        rf"$\Delta\phi = {dphi_deg:.1f}^\circ$ ($\Delta t = {dt_ns:.0f}\,\mathrm{{ns}}$)",
        ha="center",
        va="bottom",
        fontsize=8.5,
    )

  step = max(1, len(t) // 500)
  res_norm1 = res_ch1.residui / sigma_v1
  res_norm2 = res_ch2.residui / sigma_v2

  ax_res.plot(
      t_us[::step],
      res_norm1[::step],
      "o",
      markersize=2.0,
      color="#b37400",
      alpha=0.75,
      label="IN",
  )
  ax_res.plot(
      t_us[::step],
      res_norm2[::step],
      "o",
      markersize=2.0,
      color="#0b4f8a",
      alpha=0.75,
      label="OUT",
  )
  ax_res.axhline(0.0, color="black", ls="--", lw=1.0)

  plot_typo.apply_academic_ticks_and_grid(
      ax_main, scale_x="linear", scale_y="linear"
  )
  plot_typo.apply_academic_ticks_and_grid(
      ax_res, scale_x="linear", scale_y="linear"
  )
  ax_main.tick_params(axis="x", labelbottom=False)

  ax_main.set_xlim(t_us.min(), t_us.max())
  y_abs_max = max(float(np.max(np.abs(v_in))), float(np.max(np.abs(v_out))))
  ax_main.set_ylim(-1.15 * y_abs_max, 1.32 * y_abs_max)
  ax_main.yaxis.set_major_locator(ticker.MultipleLocator(0.5))

  max_res_norm = max(
      float(np.max(np.abs(res_norm1))), float(np.max(np.abs(res_norm2)))
  )
  y_res_lim = max(3.0, 1.15 * max_res_norm)
  ax_res.set_ylim(-y_res_lim, y_res_lim)
  ax_res.yaxis.set_major_locator(
      ticker.MaxNLocator(nbins=4, symmetric=True, prune="both")
  )

  ax_main.set_ylabel(r"Tensione $V(t)$ $[\mathrm{V}]$")
  ax_res.set_ylabel(r"Residui $[\sigma]$")
  ax_res.set_xlabel(r"Tempo $t$ $[\mu\mathrm{s}]$")

  ax_main.legend(
      loc="lower left",
      ncol=2,
      frameon=True,
      fancybox=False,
      facecolor="white",
      edgecolor="black",
      framealpha=1.0,
      borderpad=0.35,
      handlelength=1.4,
      fontsize=8.2,
  )

  fig.savefig(
      pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.02, dpi=300
  )
  print(f"[OK] Salvato grafico in: {pdf_path}")

  return {
      "f_media_hz": f_media,
      "vpp_in": 2.0 * A1,
      "vpp_out": 2.0 * A2,
      "gain": gain_fit,
      "gain_db": gain_db,
      "dphi_deg": dphi_deg,
      "err_dphi_deg": err_dphi_deg,
      "lag_deg": lag_deg,
  }


def main() -> None:
  # 1. Analisi fase su dati sperimentali dell'oscilloscopio (ALL0031)
  df_exp = pd.read_csv(exp_wave_path)
  with open(meta_path, encoding="utf-8") as f_meta:
    meta = json.load(f_meta)

  t_exp = df_exp["time_s"].to_numpy(dtype=float)
  v_exp_in = df_exp["CH1_V"].to_numpy(dtype=float)
  v_exp_out = df_exp["CH2_V"].to_numpy(dtype=float)

  vdiv_ch1 = float(meta["traces"]["CH1"]["vertical_scale"])
  vdiv_ch2 = float(meta["traces"]["CH2"]["vertical_scale"])
  sig_exp_in = sigma_da_scala(vdiv_ch1, metodo_risoluzione)
  sig_exp_out = sigma_da_scala(vdiv_ch2, metodo_risoluzione)

  res_exp = analizza_fase_e_plot(
      titolo_blocco=f"Oscilloscopio F0031 ({metodo_risoluzione})",
      t=t_exp,
      v_in=v_exp_in,
      v_out=v_exp_out,
      sigma_in_val=sig_exp_in,
      sigma_out_val=sig_exp_out,
      label_in=(
          rf"$V_{{\mathrm{{in,exp}}}}$ (CH1,"
          rf" ${vdiv_ch1*1e3:.0f}\,\mathrm{{mV/div}}$)"
      ),
      label_out=(
          rf"$V_{{\mathrm{{out,exp}}}}$ (CH2,"
          rf" ${vdiv_ch2*1e3:.0f}\,\mathrm{{mV/div}}$)"
      ),
      pdf_path=out_img_dir / f"waveform_fase_exp_478kHz_{cp_tag}.pdf",
      f_hint=478e3,
  )

  # 2. Analisi fase su dati sincronizzati LTspice se esiste il file *_synced.csv
  if synced_wave_path.exists():
    df_sync = pd.read_csv(synced_wave_path)
    t_sync = df_sync["time_s"].to_numpy(dtype=float)
    v_sim_in = df_sync["sim_in_V"].to_numpy(dtype=float)
    v_sim_out = df_sync["sim_out_V"].to_numpy(dtype=float)

    sig_sim_in = max(1e-4, 0.5 * (np.max(v_sim_in) - np.min(v_sim_in)) * 1e-3)
    sig_sim_out = max(
        1e-4, 0.5 * (np.max(v_sim_out) - np.min(v_sim_out)) * 1e-3
    )

    res_sim = analizza_fase_e_plot(
        titolo_blocco=(
            f"LTspice Sincronizzato ({synced_wave_path.name}, Cp ="
            f" {cp_pf:g} pF)"
        ),
        t=t_sync,
        v_in=v_sim_in,
        v_out=v_sim_out,
        sigma_in_val=sig_sim_in,
        sigma_out_val=sig_sim_out,
        label_in=rf"$V_{{\mathrm{{in,sim}}}}$ (LTspice, $C_p = {cp_pf:g}\,\mathrm{{pF}}$)",
        label_out=rf"$V_{{\mathrm{{out,sim}}}}$ (LTspice, $C_p = {cp_pf:g}\,\mathrm{{pF}}$)",
        pdf_path=out_img_dir / f"waveform_fase_sim_478kHz_{cp_tag}.pdf",
        f_hint=res_exp["f_media_hz"],
    )

    delta_tot = res_exp["dphi_deg"] - res_sim["dphi_deg"]
    delta_lag = res_exp["lag_deg"] - res_sim["lag_deg"]
    print(
        "\n==========================================================================="
    )
    print(f"CONFRONTO FASE SPERIMENTALE VS LTSPICE (Cp = {cp_pf:g} pF)")
    print(
        "==========================================================================="
    )
    print(
        f"Exp totale : {res_exp['dphi_deg']:.3f} +/-"
        f" {res_exp['err_dphi_deg']:.3f} deg | ritardo:"
        f" {res_exp['lag_deg']:.3f} deg"
    )
    print(
        f"Sim totale : {res_sim['dphi_deg']:.3f} +/-"
        f" {res_sim['err_dphi_deg']:.3f} deg | ritardo:"
        f" {res_sim['lag_deg']:.3f} deg"
    )
    print(
        f"Differenza (Exp - Sim) = {delta_tot:+.3f} deg (scarto ritardo:"
        f" {delta_lag:+.3f} deg)"
    )
    print(
        "==========================================================================="
    )
  else:
    print(
        f"\n[Info] File sincronizzato non trovato ({synced_wave_path}): eseguita"
        " solo l'analisi su oscilloscopio."
    )

  plt.show()


if __name__ == "__main__":
  main()