from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from LabPhysicsTools import plot_typo
from simulazioni_ltspice import (
    cleanup_run_files,
    export_raw_to_csv,
    load_and_clean_asc,
    parse_meas_log,
    run_ltspice_batch,
    set_param_directives,
    set_voltage_sources,
)

# ================= STILE E DIMENSIONI =================
plt.rcParams["axes.linewidth"] = 1.5
FIG_SIZE = (14, 13)
LINE_WIDTH = 1.6

STYLE_KW = {
    "textsize": 22.0,
    "labelsize": 22,
    "ticksize": 18,
    "legendsize": 17,
}
TICKS_KW = {
    "major_len": 11,
    "minor_len": 5.5,
    "major_width": 1.8,
    "minor_width": 1.5,
}
# ======================================================


def style_axis(ax: plt.Axes) -> None:
  plot_typo.apply_academic_ticks_and_grid(
      ax, scale_x="linear", scale_y="linear", **TICKS_KW
  )
  for spine in ax.spines.values():
    spine.set_linewidth(1.5)


def make_legend(ax: plt.Axes, loc: str = "lower right", ncol: int = 1) -> None:
  leg = ax.legend(
      loc=loc,
      frameon=True,
      fancybox=False,
      facecolor="white",
      edgecolor="black",
      framealpha=1.0,
      borderpad=0.35,
      handlelength=1.5,
      ncol=ncol,
  )
  leg.get_frame().set_linewidth(1.2)


def plot_simulazione(
    df_sim: pd.DataFrame,
    t_delay_s: float,
    freq_hz: float,
    v_amp: float,
    output_pdf: Path,
) -> None:
  """Disegna con plot continuo i segnali simulati Vin e Vout in un unico grafico."""
  plot_typo.setup_academic_style(**STYLE_KW)

  t_sim_us = df_sim["time_s"].to_numpy(dtype=float) * 1e6
  v_in_sim = df_sim["CH1_V"].to_numpy(dtype=float)
  v_out_sim = df_sim["CH2_V"].to_numpy(dtype=float)

  mask_pre = df_sim["time_s"].to_numpy(dtype=float) < (0.8 * t_delay_s)
  v_base_sim = (
      float(np.mean(v_out_sim[mask_pre]))
      if np.any(mask_pre)
      else float(v_out_sim[0])
  )
  idx_peak = int(np.argmax(v_out_sim))
  t_peak_us = float(t_sim_us[idx_peak])
  v_peak_sim = float(v_out_sim[idx_peak])
  dv_sim = v_peak_sim - v_base_sim

  fig, ax = plt.subplots(figsize=FIG_SIZE)

  # --- Segnale Vin simulato ---
  ax.plot(
      t_sim_us,
      v_in_sim,
      color="#d62728",
      lw=2.0,
      label=(
          rf"Sim $V_{{\mathrm{{in}}}}$ (Quadra $0\text{{-}}{v_amp:g}\,\mathrm{{V}}$, "
          rf"$f={freq_hz:g}\,\mathrm{{Hz}}$)"
      ),
      zorder=3,
  )

  # --- Segnale Vout simulato ---
  ax.plot(
      t_sim_us,
      v_out_sim,
      color="#1f77b4",
      lw=2.2,
      label=r"Sim $V_{\mathrm{out}}$ (LTspice)",
      zorder=4,
  )

  # --- Riferimenti e picco ---
  ax.axhline(0.0, color="gray", ls=":", lw=1.0, zorder=1)
  ax.axhline(
      v_base_sim,
      color="#7f7f7f",
      ls="--",
      lw=LINE_WIDTH,
      label=rf"Baseline sim $= {v_base_sim:.4f}\,\mathrm{{V}}$",
      zorder=2,
  )
  ax.plot(
      t_peak_us,
      v_peak_sim,
      "o",
      color="#ff7f0e",
      markersize=7.5,
      label=rf"Picco sim $\Delta V = {dv_sim:+.3f}\,\mathrm{{V}}$",
      zorder=5,
  )

  y_min = min(float(np.min(v_in_sim)), float(np.min(v_out_sim)))
  y_max = max(float(np.max(v_in_sim)), float(np.max(v_out_sim)))
  margin = 0.08 * (y_max - y_min)

  style_axis(ax)
  ax.set_xlabel(r"Tempo $t$ $[\mu\mathrm{s}]$")
  ax.set_ylabel(r"Tensione $V$ $[\mathrm{V}]$")
  ax.set_xlim(float(np.min(t_sim_us)), float(np.max(t_sim_us)))
  ax.set_ylim(y_min - margin, y_max + margin)
  make_legend(ax, loc="upper right", ncol=1)

  fig.savefig(
      output_pdf,
      format="pdf",
      bbox_inches="tight",
      pad_inches=0.02,
      dpi=300,
  )
  print(f"[OK] Grafico simulazione salvato in: {output_pdf}")
  plt.show()


def main() -> None:
  sim_name = "sim_shaper"
  circuit_name = "shaper"

  v_sq_amp = 1.0
  freq_hz = 100.0
  t_period = 1.0 / freq_hz
  t_pulse = 0.5 * t_period
  t_delay = 50.0e-6
  t_rise = 5.0e-9

  t_start = 0.0
  # Per vedere il singolo fronte di salita usa es. 300e-6;
  # per l'intero periodo (fronte salita + discesa) usa t_delay + t_period.
  t_stop = 300.0e-6
  dt_max = 50.0e-9

  vg_expr = (
      f"PULSE(0 {v_sq_amp:g} {t_delay:g} {t_rise:g} {t_rise:g} "
      f"{t_pulse:g} {t_period:g})"
  )
  v_pos = 14.999
  v_neg = -15.005

  circuit_params = {
      "RG": 50.0,
      "Ccavo": 100.0e-12,
      "Csh1": 171.0e-12,
      "Rsh1": 81.114e3,
      "Rsh2": 81.097e3,
      "Csh2": 171.0e-12,
      "Cs1": 0.1e-6,
      "Cs2": 0.1e-6,
  }

  script_dir = Path(__file__).resolve().parent
  base_dir = Path(
      "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
      "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
  )
  sim_root = base_dir / "ANALISI_DATI/SIMULAZIONI"
  out_img_dir = base_dir / "PRESENTAZIONE/IMMAGINI"

  candidates = [
      sim_root / f"{circuit_name}.asc",
      script_dir / f"{circuit_name}.asc",
      base_dir / f"{circuit_name}.asc",
  ]
  base_asc_path = next((p for p in candidates if p.exists()), None)
  if base_asc_path is None:
    raise FileNotFoundError(
        f"File {circuit_name}.asc non trovato in: "
        + ", ".join(str(p) for p in candidates)
    )

  base_asc = load_and_clean_asc(base_asc_path)

  work_dir = script_dir / f"sim_batch_{sim_name}"
  out_dir = sim_root / sim_name
  wave_dir = out_dir / "waveforms"

  work_dir.mkdir(parents=True, exist_ok=True)
  out_dir.mkdir(parents=True, exist_ok=True)
  wave_dir.mkdir(parents=True, exist_ok=True)
  out_img_dir.mkdir(parents=True, exist_ok=True)

  directives = (
      f"\nTEXT -336 220 Left 2 !.options plotwinsize=0\n"
      f"TEXT -336 250 Left 2 !.save V(CH1) V(CH2)\n"
      f"TEXT -336 280 Left 2 !.tran {t_start:.6e} {t_stop:.6e} 0 {dt_max:.6e}\n"
      f"TEXT -336 310 Left 2 !.meas TRAN vout_base AVG V(CH2) FROM 0 TO {0.8*t_delay:.6e}\n"
      f"TEXT -336 340 Left 2 !.meas TRAN vout_max MAX V(CH2) FROM {t_delay:.6e} TO {t_stop:.6e}\n"
      f"TEXT -336 370 Left 2 !.meas TRAN t_peak FIND time WHEN V(CH2)=vout_max\n"
      f"TEXT -336 400 Left 2 !.meas TRAN vout_amp PARAM vout_max-vout_base\n"
  )
  asc_mod = set_voltage_sources(base_asc, vg=vg_expr, v_pos=v_pos, v_neg=v_neg)
  asc_final = set_param_directives(asc_mod, circuit_params) + directives

  run_name = f"quadra_{v_sq_amp:g}V_{freq_hz:g}Hz"
  run_asc = work_dir / f"{run_name}.asc"
  run_asc.write_text(asc_final, encoding="utf-8")

  keep_logs = True
  try:
    run_ltspice_batch(run_asc, work_dir)

    raw_file = work_dir / f"{run_name}.raw"
    wave_csv = wave_dir / f"{run_name}_waveform.csv"
    df_wave = export_raw_to_csv(raw_file, wave_csv)

    log_file = work_dir / f"{run_name}.log"
    meas = parse_meas_log(log_file) if log_file.exists() else {}

    print(f"Baseline Vout (DC)         = {meas.get('vout_base', float('nan')):.4f} V")
    print(f"Picco Vout massimo         = {meas.get('vout_max', float('nan')):.4f} V")
    print(f"Ampiezza netta dVout       = {meas.get('vout_amp', float('nan')):.4f} V")
    print(
        f"Istante picco (da t_delay) = "
        f"{(meas.get('t_peak', float('nan')) - t_delay)*1e6:.2f} us"
    )

    output_pdf = out_img_dir / f"shaper_sim_{v_sq_amp:g}V_{freq_hz:g}Hz.pdf"
    plot_simulazione(
        df_sim=df_wave,
        t_delay_s=t_delay,
        freq_hz=freq_hz,
        v_amp=v_sq_amp,
        output_pdf=output_pdf,
    )
  finally:
    cleanup_run_files(run_asc, keep_log=keep_logs)

  if work_dir.exists() and not any(work_dir.iterdir()):
    work_dir.rmdir()


if __name__ == "__main__":
  main()