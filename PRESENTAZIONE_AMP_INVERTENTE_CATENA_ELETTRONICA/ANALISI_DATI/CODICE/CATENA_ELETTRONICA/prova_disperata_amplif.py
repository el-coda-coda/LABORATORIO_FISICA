from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from componenti_catena import get_component_params
from waveform_sync_plot import (
    DEFAULT_BASE_DIR,
    DEFAULT_STYLE_KW,
    SyncConfig,
    create_styled_figure,
    extract_waveform,
    finalize_and_save,
    get_sim_timing_from_exp,
    get_time_limits,
    plot_combined_waveform_and_residuals,
    plot_residuals_figure,
    run_ltspice_circuit,
    synchronize_waveforms,
)


def waveform_to_pwl_expr(
    t: np.ndarray,
    v: np.ndarray,
    max_points: int = 4000,
    t_shift: float = 0.0,
) -> str:
  """Converte una forma d'onda (t, v) in una stringa PWL(...) per LTspice."""
  t_arr = np.asarray(t, dtype=float) + float(t_shift)
  v_arr = np.asarray(v, dtype=float)

  mask = np.isfinite(t_arr) & np.isfinite(v_arr)
  t_arr = t_arr[mask]
  v_arr = v_arr[mask]
  if t_arr.size < 2:
    raise ValueError("Servono almeno 2 punti validi per costruire un PWL.")

  order = np.argsort(t_arr)
  t_arr = t_arr[order]
  v_arr = v_arr[order]
  t_unique, unique_idx = np.unique(t_arr, return_index=True)
  v_unique = v_arr[unique_idx]

  if t_unique[0] < 0.0:
    t_unique = t_unique - t_unique[0]

  if t_unique.size > max_points:
    idx = np.linspace(0, t_unique.size - 1, max_points, dtype=int)
    idx[0] = 0
    idx[-1] = t_unique.size - 1
    t_unique = t_unique[idx]
    v_unique = v_unique[idx]

  pairs = [f"{ti:.6e} {vi:.6e}" for ti, vi in zip(t_unique, v_unique)]
  return "PWL(" + " ".join(pairs) + ")"


def _add_title_and_save_combined(
    df_synced,
    out_exp_col: str | None,
    in_exp_col: str | None,
    output_path: Path,
    title: str,
    xlim: tuple[float, float] | None,
    ylim_vout: tuple[float, float],
    ylim_vin: tuple[float, float],
    ylim_res: tuple[float, float] | None = None,
    main_legend_loc: str = "upper right",
    res_legend_loc: str = "lower right",
) -> None:
  """Genera il grafico combinato e aggiunge il titolo sopra l'asse superiore."""
  fig, (ax_vout, _, _) = plot_combined_waveform_and_residuals(
      df_synced=df_synced,
      out_exp_col=out_exp_col,
      in_exp_col=in_exp_col,
      output_pdf=output_path,
      xlim=xlim,
      ylim_vout=ylim_vout,
      ylim_vin=ylim_vin,
      ylim_res=ylim_res,
      main_legend_loc=main_legend_loc,
      res_legend_loc=res_legend_loc,
      show=False,
  )
  ax_vout.set_title(title, fontsize=DEFAULT_STYLE_KW["textsize"], pad=12)
  fig.tight_layout(pad=0.25, rect=[0.0, 0.0, 1.0, 0.96])
  output_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(
      output_path,
      format="png",
      bbox_inches="tight",
      pad_inches=0.05,
      dpi=300,
  )
  print(f"[OK] Grafico combinato salvato in: {output_path}")


def main() -> None:
  # --- 1. Parametri impulso iniziale e tempi ---
  v_pulse_amp = -1.02
  t_delay = 10.0e-6
  t_rise = 5.0e-9
  t_pulse = 10.0e-6
  t_period = 5.0e-3
  t_stop = 140.0e-6
  dt_max = 20.0e-9

  script_dir = Path(__file__).resolve().parent
  sim_root = DEFAULT_BASE_DIR / "ANALISI_DATI/SIMULAZIONI"
  out_img_dir = DEFAULT_BASE_DIR / "PRESENTAZIONE/IMMAGINI"

  exp_stage1_csv: Path | None = None
  exp_stage2_csv = (
      DEFAULT_BASE_DIR
      / "MISURE_UTILI_CATENA/STADIO_FINALE_NO_BIAS/stadio_finale_campana_T10us_250Hz_medie/waveforms.csv"
  )

  # Timing unificato per entrambe le simulazioni
  if exp_stage2_csv.exists():
    t_delay, t_stop = get_sim_timing_from_exp(
        exp_csv=exp_stage2_csv,
        channel_trig="CH1",
        slope="falling",
        default_delay=t_delay,
        default_stop=t_stop,
    )
  dt_max = min(dt_max, t_stop / 5000.0)

  run_tag = f"T{t_pulse*1e6:g}us"
  stage1_run_name = f"stage1_no_bias_no_finale_{run_tag}"
  stage2_run_name = f"stage2_stadio_finale_no_bias_{run_tag}"

  stage1_wave_csv = (
      sim_root / "sim_disaccoppiato/waveforms" / f"{stage1_run_name}_waveform.csv"
  )
  stage2_wave_csv = (
      sim_root / "sim_disaccoppiato/waveforms" / f"{stage2_run_name}_waveform.csv"
  )

  directives_common = (
      f"\nTEXT -336 220 Left 2 !.options plotwinsize=0\n"
      f"TEXT -336 250 Left 2 !.save V(CH1) V(CH2)\n"
      f"TEXT -336 280 Left 2 !.tran 0 {t_stop:.6e} 0 {dt_max:.6e}\n"
      f"TEXT -336 310 Left 2 !.meas TRAN vout_base AVG V(CH2) FROM 0 TO {0.8*t_delay:.6e}\n"
      f"TEXT -336 340 Left 2 !.meas TRAN vout_max MAX V(CH2) FROM {t_delay:.6e} TO {t_stop:.6e}\n"
      f"TEXT -336 370 Left 2 !.meas TRAN t_peak FIND time WHEN V(CH2)=vout_max\n"
      f"TEXT -336 400 Left 2 !.meas TRAN vout_amp PARAM vout_max-vout_base\n"
  )

  # =========================================================================
  # FASE A: catena_completa_no_bias_no_finale.asc con impulso PULSE
  # =========================================================================
  sources_stage1 = {
      "VG": (
          f"PULSE(0 {v_pulse_amp:g} {t_delay:g} {t_rise:g} {t_rise:g} "
          f"{t_pulse:g} {t_period:g})"
      ),
      "V+": 15.039,
      "V-": -15.022,
  }
  params_stage1 = get_component_params("catena_completa_no_bias")

  df_stage1, _ = run_ltspice_circuit(
      asc_candidates=[
          sim_root / "catena_completa_no_bias_no_finale.asc",
          script_dir / "catena_completa_no_bias_no_finale.asc",
          DEFAULT_BASE_DIR / "catena_completa_no_bias_no_finale.asc",
      ],
      run_name=stage1_run_name,
      sources=sources_stage1,
      circuit_params=params_stage1,
      directives=directives_common,
      work_dir=script_dir / "sim_batch_decouple_s1",
      wave_csv=stage1_wave_csv,
  )

  files_s1: dict[str, Path] = {"sim": stage1_wave_csv}
  if exp_stage1_csv is not None and exp_stage1_csv.exists():
    files_s1["exp"] = exp_stage1_csv

  cfg_s1 = SyncConfig(
      enabled=True,
      ref_name="sim",
      channel_ref="CH1",
      channel_sync="CH1",
      slope="falling",
      level=None,
      anchor_sync="nearest",
  )
  synced_s1, df_sync_s1 = synchronize_waveforms(files_s1, cfg_s1)

  fig1, ax1 = create_styled_figure()
  t_s1, ch_s1 = synced_s1["sim"]
  ax1.plot(t_s1, ch_s1["CH1"], lw=2.0, label=r"Sim $V_{\mathrm{in}}$ (VG)")
  ax1.plot(
      t_s1,
      ch_s1["CH2"],
      lw=2.2,
      label=r"Sim $V_{\mathrm{out,1}}$ (uscita shaper comp.)",
  )
  if "exp" in synced_s1:
    t_e1, ch_e1 = synced_s1["exp"]
    if "CH1" in ch_e1:
      ax1.scatter(t_e1, ch_e1["CH1"], s=3.0, alpha=0.7, label=r"Exp $V_{\mathrm{in}}$")
    if "CH2" in ch_e1:
      ax1.scatter(
          t_e1, ch_e1["CH2"], s=3.2, alpha=0.75, label=r"Exp $V_{\mathrm{out,1}}$"
      )
  ax1.set_title(
      rf"Catena senza finale (Sim): $V_{{\mathrm{{in}}}}$ e uscita shaper comp. (${run_tag}$)",
      fontsize=DEFAULT_STYLE_KW["textsize"],
      pad=12,
  )
  finalize_and_save(
      fig=fig1,
      ax=ax1,
      x_data=df_sync_s1["time_s"].to_numpy(dtype=float),
      output_pdf=out_img_dir / f"fase1_shaper_comp_sovrapposizione_{run_tag}.png",
      xlim=get_time_limits(synced_s1, target_name="exp", fallback_name="sim"),
      legend_loc="lower right",
      show=False,
  )

  # Estrae V(CH2) dalla Fase A per darla come ingresso PWL a stadio_finale_no_bias.asc
  t_ch2_s1, v_ch2_s1 = extract_waveform(df_stage1, channel="CH2")
  pwl_vg_stage2 = waveform_to_pwl_expr(t_ch2_s1, v_ch2_s1, max_points=4000)

  # =========================================================================
  # FASE B: stadio_finale_no_bias.asc pilotato con PWL da Fase A
  # =========================================================================
  sources_stage2 = {
      "VG": pwl_vg_stage2,
      "V+": 15.039,
      "V-": -15.022,
  }
  try:
    params_stage2 = get_component_params("stadio_finale_no_bias")
  except Exception:
    params_stage2 = get_component_params("catena_completa_no_bias")

  run_ltspice_circuit(
      asc_candidates=[
          sim_root / "stadio_finale_no_bias.asc",
          script_dir / "stadio_finale_no_bias.asc",
          DEFAULT_BASE_DIR / "stadio_finale_no_bias.asc",
      ],
      run_name=stage2_run_name,
      sources=sources_stage2,
      circuit_params=params_stage2,
      directives=directives_common,
      work_dir=script_dir / "sim_batch_decouple_s2",
      wave_csv=stage2_wave_csv,
  )

  files_s2: dict[str, Path] = {"sim": stage2_wave_csv}
  if exp_stage2_csv.exists():
    files_s2["exp"] = exp_stage2_csv

  cfg_s2 = SyncConfig(
      enabled=True,
      ref_name="exp" if exp_stage2_csv.exists() else "sim",
      channel_ref="CH2",
      channel_sync="CH2",
      slope="rising",
      level=None,
      anchor_sync="nearest",
  )
  synced_s2, df_sync_s2 = synchronize_waveforms(files_s2, cfg_s2)

  out_sync_s2_csv = (
      sim_root / "sim_disaccoppiato/waveforms_synced" / f"{stage2_run_name}_sync.csv"
  )
  out_sync_s2_csv.parent.mkdir(parents=True, exist_ok=True)
  df_sync_s2.to_csv(out_sync_s2_csv, index=False)

  x_limits_s2 = get_time_limits(synced_s2, target_name="exp", fallback_name="sim")

  residual_pairs_s2: list[tuple[str, str, str, str]] = []
  in_exp_col: str | None = None
  out_exp_col: str | None = None

  if "exp" in synced_s2:
    _, ch_e2 = synced_s2["exp"]
    if "CH1" in ch_e2:
      in_exp_col = "CH1_exp_V"
      residual_pairs_s2.append(
          ("CH1_exp_V", "CH1_sim_V", r"$\Delta V_{\mathrm{in}}$", "#d62728")
      )
    if "CH2" in ch_e2:
      out_exp_col = "CH2_exp_V"
      residual_pairs_s2.append(
          ("CH2_exp_V", "CH2_sim_V", r"$\Delta V_{\mathrm{out}}$", "#1f77b4")
      )

  if residual_pairs_s2:
    plot_residuals_figure(
        df_synced=df_sync_s2,
        channel_pairs=residual_pairs_s2,
        output_pdf=out_img_dir / f"fase2_stadio_finale_residui_{run_tag}.png",
        xlim=x_limits_s2,
        ylim=None,
        legend_loc="lower right",
        show=False,
    )
    res_png = out_img_dir / f"fase2_stadio_finale_residui_{run_tag}.png"
    if res_png.exists():
      print(f"[OK] Residui salvati e verificati in: {res_png}")

  out_comb_png = out_img_dir / f"fase2_stadio_finale_confronto_{run_tag}.png"
  _add_title_and_save_combined(
      df_synced=df_sync_s2,
      out_exp_col=out_exp_col,
      in_exp_col=in_exp_col,
      output_path=out_comb_png,
      title=rf"Stadio finale (No Bias) disaccoppiato PWL: confronto e residui (${run_tag}$)",
      xlim=x_limits_s2,
      ylim_vout=(-0.2, 3.30),
      ylim_vin=(-1.25, 1.25),
      ylim_res=None,
      main_legend_loc="upper right",
      res_legend_loc="lower right",
  )

  plt.show()


if __name__ == "__main__":
  main()