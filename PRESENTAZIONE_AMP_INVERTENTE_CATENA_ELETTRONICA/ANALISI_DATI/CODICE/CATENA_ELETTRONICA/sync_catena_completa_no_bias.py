from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from componenti_catena import get_component_params
from waveform_sync_plot import (
    DEFAULT_BASE_DIR,
    SyncConfig,
    create_styled_figure,
    finalize_and_save,
    get_sim_timing_from_exp,
    get_time_limits,
    plot_combined_waveform_and_residuals,
    plot_residuals_figure,
    run_ltspice_circuit,
    synchronize_waveforms,
)

# Se il CSV sperimentale ha un solo canale (uscita senza CH1), imposta qui
# il nome del canale presente nel CSV ("CH1" oppure "CH2").
EXP_SINGLE_CHANNEL: str | None = None


def main() -> None:
  # --- Impostazioni locali di segnale, tensioni e tempi ---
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
  run_name = f"impulso_T_campana{t_pulse*1e6:g}us"
  wave_csv = (
      sim_root / "sim_catena_completa_no_bias/waveforms" / f"{run_name}_waveform.csv"
  )
  files_to_sync: dict[str, Path] = {"sim": wave_csv}
  exp_csv = (
      DEFAULT_BASE_DIR
      / "MISURE_UTILI_CATENA/STADIO_FINALE_NO_BIAS/stadio_finale_campana_T10us_250Hz_medie/waveforms.csv"
  )
  if exp_csv.exists():
    files_to_sync["exp"] = exp_csv

  t_delay, t_stop = get_sim_timing_from_exp(
      exp_csv=exp_csv,
      channel_trig=EXP_SINGLE_CHANNEL or "CH1",
      slope="rising" if EXP_SINGLE_CHANNEL is not None else "falling",
      default_delay=t_delay,
      default_stop=t_stop,
  )

  sources = {
      "VG": (
          f"PULSE(0 {v_pulse_amp:g} {t_delay:g} {t_rise:g} {t_rise:g} "
          f"{t_pulse:g} {t_period:g})"
      ),
      "V+": 15.039,
      "V-": -15.022,
  }

  # --- Componenti dal modulo esterno ---
  circuit_params = get_component_params(
      "catena_completa_no_bias"
  )  # , overrides={"Csh2": 1.63381e-10, "Csh1": 1.54047e-10, "Cpre": 1.91781e-10})

  directives = (
      f"\nTEXT -336 220 Left 2 !.options plotwinsize=0\n"
      f"TEXT -336 250 Left 2 !.save V(CH1) V(CH2)\n"
      f"TEXT -336 280 Left 2 !.tran 0 {t_stop:.6e} 0 {dt_max:.6e}\n"
      f"TEXT -336 310 Left 2 !.meas TRAN vout_base AVG V(CH2) FROM 0 TO {0.8*t_delay:.6e}\n"
      f"TEXT -336 340 Left 2 !.meas TRAN vout_max MAX V(CH2) FROM {t_delay:.6e} TO {t_stop:.6e}\n"
      f"TEXT -336 370 Left 2 !.meas TRAN t_peak FIND time WHEN V(CH2)=vout_max\n"
      f"TEXT -336 400 Left 2 !.meas TRAN vout_amp PARAM vout_max-vout_base\n"
  )
  run_ltspice_circuit(
      asc_candidates=[
          sim_root / "catena_completa_no_bias.asc",
          script_dir / "catena_completa_no_bias.asc",
          DEFAULT_BASE_DIR / "catena_completa_no_bias.asc",
      ],
      run_name=run_name,
      sources=sources,
      circuit_params=circuit_params,
      directives=directives,
      work_dir=script_dir / "sim_batch_catena",
      wave_csv=wave_csv,
  )

  if EXP_SINGLE_CHANNEL is not None:
    cfg = SyncConfig(
        enabled=True,
        ref_name="sim",
        channel_ref="CH2",
        channel_sync={"sim": "CH2", "exp": EXP_SINGLE_CHANNEL},
        slope="rising",
        level=None,
        anchor_sync="nearest",
    )
  else:
    cfg = SyncConfig(
        enabled=True,
        ref_name="sim",
        channel_ref="CH1",
        channel_sync="CH1",
        slope="falling",
        level=None,
        anchor_sync="nearest",
    )

  synced_map, df_synced = synchronize_waveforms(files_to_sync, cfg)
  out_sync_csv = (
      sim_root
      / "sim_catena_completa_no_bias/waveforms_synced"
      / f"{run_name}_sync.csv"
  )
  out_sync_csv.parent.mkdir(parents=True, exist_ok=True)
  df_synced.to_csv(out_sync_csv, index=False)

  # --- Figura 1: Forme d'onda sovrapposte ---
  fig, ax = create_styled_figure()
  t_sim, ch_sim = synced_map["sim"]
  ax.plot(
      t_sim, ch_sim["CH1"], color="#d62728", lw=2.0, label=r"Sim $V_{\mathrm{in}}$"
  )
  ax.plot(
      t_sim, ch_sim["CH2"], color="#1f77b4", lw=2.2, label=r"Sim $V_{\mathrm{out}}$"
  )

  residual_pairs: list[tuple[str, str, str, str]] = []
  in_exp_col: str | None = None
  out_exp_col: str | None = None

  if "exp" in synced_map:
    t_exp, ch_exp = synced_map["exp"]
    if EXP_SINGLE_CHANNEL is not None:
      exp_key = EXP_SINGLE_CHANNEL.upper()
      if exp_key not in ch_exp and len(ch_exp) == 1:
        exp_key = next(iter(ch_exp.keys()))
      ax.scatter(
          t_exp,
          ch_exp[exp_key],
          marker=".",
          color="#2ca02c",
          s=3.2,
          alpha=0.75,
          label=r"Exp $V_{\mathrm{out}}$",
      )
      out_exp_col = f"{exp_key}_exp_V"
      residual_pairs.append(
          (out_exp_col, "CH2_sim_V", r"$\Delta V_{\mathrm{out}}$", "#1f77b4")
      )
    else:
      if "CH1" in ch_exp:
        ax.scatter(
            t_exp,
            ch_exp["CH1"],
            marker=".",
            color="#111111",
            s=3.0,
            label=r"Exp $V_{\mathrm{in}}$",
        )
        in_exp_col = "CH1_exp_V"
        residual_pairs.append(
            ("CH1_exp_V", "CH1_sim_V", r"$\Delta V_{\mathrm{in}}$", "#d62728")
        )
      if "CH2" in ch_exp:
        ax.scatter(
            t_exp,
            ch_exp["CH2"],
            marker=".",
            color="#2ca02c",
            s=3.2,
            alpha=0.75,
            label=r"Exp $V_{\mathrm{out}}$",
        )
        out_exp_col = "CH2_exp_V"
        residual_pairs.append(
            ("CH2_exp_V", "CH2_sim_V", r"$\Delta V_{\mathrm{out}}$", "#1f77b4")
        )

  t_x = df_synced["time_s"].to_numpy(dtype=float)
  x_limits = get_time_limits(synced_map, target_name="exp", fallback_name="sim")

  finalize_and_save(
      fig=fig,
      ax=ax,
      x_data=t_x,
      output_pdf=out_img_dir / f"catena_no_bias_sync_T{t_pulse*1e6:g}us.png",
      xlim=x_limits,
      ylim=(-1.15, 3.4),
      legend_loc="lower right",
      show=False,
  )

  # --- Figura 2: Grafico dei residui (Exp - Sim) ---
  if residual_pairs:
    plot_residuals_figure(
        df_synced=df_synced,
        channel_pairs=residual_pairs,
        output_pdf=out_img_dir / f"catena_no_bias_residui_T{t_pulse*1e6:g}us.png",
        xlim=x_limits,
        ylim=(-25.0, 25.0),
        legend_loc="lower right",
        show=False,
    )

  # --- Figura 3: Grafico combinato (Forme d'onda + Residui) ---
  plot_combined_waveform_and_residuals(
      df_synced=df_synced,
      out_exp_col=out_exp_col,
      in_exp_col=in_exp_col,
      output_pdf=out_img_dir / f"catena_no_bias_tutto_T{t_pulse*1e6:g}us.png",
      xlim=x_limits,
      ylim_vout=(-0.2, 3.30),
      ylim_vin=(-1.25, 1.25),
      # ylim_res=(-400, 400),
      main_legend_loc="upper right",
      res_legend_loc="lower right",
  )

  plt.show()


if __name__ == "__main__":
  main()