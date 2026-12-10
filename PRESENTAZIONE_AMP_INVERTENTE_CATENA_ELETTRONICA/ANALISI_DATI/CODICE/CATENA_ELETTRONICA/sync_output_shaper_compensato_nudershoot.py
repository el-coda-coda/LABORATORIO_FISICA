from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from componenti_catena import get_component_params
from waveform_sync_plot import (
    DEFAULT_BASE_DIR,
    SyncConfig,
    get_sim_timing_from_exp,
    plot_typo,
    run_ltspice_circuit,
    synchronize_waveforms,
)

# Se il CSV sperimentale ha un solo canale (uscita senza CH1), imposta qui
# il nome del canale presente nel CSV ("CH1" oppure "CH2").
EXP_SINGLE_CHANNEL: str | None = None


def _params_rpz_zero(base: dict[str, float]) -> dict[str, float]:
  cleaned = {k: v for k, v in base.items() if k.lower() != "rpz"}
  cleaned["Rpz"] = 1e15
  return cleaned


def _xlim_from_points(t_list: list[np.ndarray], pad_frac: float = 0.02) -> tuple[float, float]:
  mins = [float(np.min(a[np.isfinite(a)])) for a in t_list if np.any(np.isfinite(a))]
  maxs = [float(np.max(a[np.isfinite(a)])) for a in t_list if np.any(np.isfinite(a))]
  if not mins or not maxs:
    return (0.0, 140.0e-6)
  lo, hi = max(mins), min(maxs)
  if hi <= lo:
    lo, hi = min(mins), max(maxs)
  pad = pad_frac * (hi - lo) if hi > lo else 1.0e-6
  return (lo - pad, hi + pad)


def main() -> None:
  # --- Impostazioni locali di segnale, tensioni e tempi ---
  v_pulse_amp = -1.02
  t_delay = 10.0e-6
  t_rise = 5.0e-9
  t_pulse = 5.0e-6
  t_period = 5.0e-3
  t_stop = 140.0e-6
  dt_max = 20.0e-9

  script_dir = Path(__file__).resolve().parent
  sim_root = DEFAULT_BASE_DIR / "ANALISI_DATI/SIMULAZIONI"
  out_img_dir = DEFAULT_BASE_DIR / "PRESENTAZIONE/IMMAGINI"
  asc_candidates = [
      sim_root / "shaper_compensato.asc",
      script_dir / "shaper_compensato.asc",
      DEFAULT_BASE_DIR / "shaper_compensato.asc",
  ]

  params_comp = get_component_params("shaper_compensato")
  try:
    params_under = get_component_params("shaper_compensato", {"Rpz": 1e15})
  except TypeError:
    params_under = _params_rpz_zero(params_comp)

  casi = [
      {
          "key": "comp",
          "exp_csv": (
              DEFAULT_BASE_DIR
              / "MISURE_UTILI_CATENA/shaper_compensato_T5us_200Hz_medie/waveforms.csv"
          ),
          "run_name": f"impulso_comp_T{t_pulse*1e6:g}us",
          "sim_dir": sim_root / "sim_shaper_compensato",
          "work_dir": script_dir / "sim_batch_shaper_comp",
          "circuit_params": params_comp,
          "exp_label": r"Exp $V_{\mathrm{out}}$ (compensato)",
          "sim_label": r"Sim $V_{\mathrm{out}}$ ($R_{\mathrm{pz}}$)",
          "exp_color": "#2ca02c",
          "sim_color": "#1f77b4",
          "ylim": (0.0, 0.24),
      },
      {
          "key": "undershoot",
          "exp_csv": (
              DEFAULT_BASE_DIR
              / "MISURE_UTILI_CATENA/shaper_compensato_undershoot_T5us_200Hz_medie/waveforms.csv"
          ),
          "run_name": f"impulso_under_T{t_pulse*1e6:g}us",
          "sim_dir": sim_root / "sim_shaper_compensato_under",
          "work_dir": script_dir / "sim_batch_shaper_comp_under",
          "circuit_params": params_under,
          "exp_label": r"Exp $V_{\mathrm{out}}$ (undershoot)",
          "sim_label": r"Sim $V_{\mathrm{out}}$ ($R_{\mathrm{pz}}=0$)",
          "exp_color": "#ff7f0e",
          "sim_color": "#d62728",
          "ylim": (-0.025, 0.155),
      },
  ]

  plot_typo.setup_academic_style(
      textsize=20.0, labelsize=20, ticksize=17, legendsize=16
  )
  fig, (ax_top, ax_bot) = plt.subplots(
      2, 1, figsize=(13, 10), sharex=False, gridspec_kw={"hspace": 0.30}
  )
  axes_map = {"comp": ax_top, "undershoot": ax_bot}

  for caso in casi:
    exp_csv: Path = caso["exp_csv"]
    run_name: str = caso["run_name"]
    wave_csv = caso["sim_dir"] / "waveforms" / f"{run_name}_waveform.csv"
    ax = axes_map[caso["key"]]

    files_to_sync: dict[str, Path] = {"sim": wave_csv}
    if exp_csv.exists():
      files_to_sync["exp"] = exp_csv

    t_delay, t_stop = get_sim_timing_from_exp(
        exp_csv=exp_csv,
        channel_trig=EXP_SINGLE_CHANNEL or "CH1",
        slope="rising" if EXP_SINGLE_CHANNEL is not None else "falling",
        default_delay=10.0e-6,
        default_stop=140.0e-6,
    )

    sources = {
        "VG": (
            f"PULSE(0 {v_pulse_amp:g} {t_delay:g} {t_rise:g} {t_rise:g} "
            f"{t_pulse:g} {t_period:g})"
        ),
        "V+": 14.999,
        "V-": -15.005,
    }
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
        asc_candidates=asc_candidates,
        run_name=run_name,
        sources=sources,
        circuit_params=caso["circuit_params"],
        directives=directives,
        work_dir=caso["work_dir"],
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
        caso["sim_dir"] / "waveforms_synced" / f"{run_name}_sync.csv"
    )
    out_sync_csv.parent.mkdir(parents=True, exist_ok=True)
    df_synced.to_csv(out_sync_csv, index=False)

    t_sim, ch_sim = synced_map["sim"]
    ax.plot(
        t_sim, ch_sim["CH2"], color=caso["sim_color"], lw=2.2, label=caso["sim_label"]
    )
    t_bounds = [np.asarray(t_sim, dtype=float)]

    if "exp" in synced_map:
      t_exp, ch_exp = synced_map["exp"]
      exp_key = (
          EXP_SINGLE_CHANNEL.upper()
          if EXP_SINGLE_CHANNEL is not None
          else "CH2"
      )
      if exp_key not in ch_exp and len(ch_exp) == 1:
        exp_key = next(iter(ch_exp.keys()))
      if exp_key in ch_exp:
        ax.plot(
            t_exp,
            ch_exp[exp_key],
            ".",
            color=caso["exp_color"],
            ms=3.2,
            alpha=0.75,
            label=caso["exp_label"],
        )
        t_bounds.append(np.asarray(t_exp, dtype=float))

    plot_typo.apply_academic_ticks_and_grid(ax, scale_x="linear", scale_y="linear")
    ax.set_xlim(*_xlim_from_points(t_bounds))
    ax.set_ylim(*caso["ylim"])
    ax.set_ylabel(r"$V_{\mathrm{out}}$ $[\mathrm{V}]$")
    ax.set_xlabel(r"Time $[\mathrm{s}]$")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="black")

  out_img_dir.mkdir(parents=True, exist_ok=True)
  out_pdf = out_img_dir / f"shaper_comp_vs_undershoot_T{t_pulse*1e6:g}us.pdf"
  fig.tight_layout()
  fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
  plt.show()


if __name__ == "__main__":
  main()