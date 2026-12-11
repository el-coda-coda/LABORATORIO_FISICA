from __future__ import annotations

from pathlib import Path
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from componenti_catena import get_component_params
from LabPhysicsTools import plot_typo
from waveform_sync_plot import (
    DEFAULT_BASE_DIR,
    DEFAULT_STYLE_KW,
    DEFAULT_TICKS_KW,
    SyncConfig,
    get_sim_timing_from_exp,
    run_ltspice_circuit,
    synchronize_waveforms,
)

try:
  from impostazioni_colori import (
      COLOR_FIT_1,
      COLOR_VIN_EXP,
      COLOR_VOUT_EXP,
      COLOR_VOUT_SIM,
  )
except ImportError:
  COLOR_VOUT_EXP = "tab:blue"
  COLOR_VOUT_SIM = "#2ca02c"
  COLOR_VIN_EXP = "tab:red"
  COLOR_FIT_1 = "#ff7f0e"

# Se il CSV sperimentale ha un solo canale (uscita senza CH1), imposta qui
# il nome del canale presente nel CSV ("CH1" oppure "CH2").
EXP_SINGLE_CHANNEL: str | None = None
DEFAULT_LEGEND_MARKERSIZE: float = 15.0


def _params_rpz_zero(base: dict[str, float]) -> dict[str, float]:
  cleaned = {k: v for k, v in base.items() if k.lower() != "rpz"}
  cleaned["Rpz"] = 1e15
  return cleaned


def _xlim_from_points(
    t_list: list[np.ndarray], pad_frac: float = 0.02
) -> tuple[float, float]:
  mins = [
      float(np.min(a[np.isfinite(a)])) for a in t_list if np.any(np.isfinite(a))
  ]
  maxs = [
      float(np.max(a[np.isfinite(a)])) for a in t_list if np.any(np.isfinite(a))
  ]
  if not mins or not maxs:
    return (0.0, 140.0e-6)
  lo, hi = max(mins), min(maxs)
  if hi <= lo:
    lo, hi = min(mins), max(maxs)
  pad = pad_frac * (hi - lo) if hi > lo else 1.0e-6
  return (lo - pad, hi + pad)


def _style_axis(ax: plt.Axes) -> None:
  """Applica tacche, griglia, dimensioni tick e spessore bordi coerenti."""
  plot_typo.apply_academic_ticks_and_grid(
      ax, scale_x="linear", scale_y="linear", **DEFAULT_TICKS_KW
  )
  ax.tick_params(
      axis="both", which="major", labelsize=DEFAULT_STYLE_KW["ticksize"]
  )
  for spine in ax.spines.values():
    spine.set_linewidth(1.5)


def _style_legend(ax: plt.Axes, loc: str = "upper right") -> None:
  """Applica legenda squadrata con dimensione font e marker coerenti."""
  leg = ax.legend(
      loc=loc,
      fontsize=DEFAULT_STYLE_KW["legendsize"],
      frameon=True,
      fancybox=False,
      facecolor="white",
      edgecolor="black",
      framealpha=1.0,
      borderpad=0.35,
      handlelength=1.5,
      markerscale=DEFAULT_LEGEND_MARKERSIZE,
  )
  leg.get_frame().set_linewidth(1.2)
  handles = getattr(leg, "legend_handles", getattr(leg, "legendHandles", []))
  for h in handles:
    if hasattr(h, "set_markersize"):
      cur_ms = h.get_markersize()
      if cur_ms and cur_ms > 0:
        h.set_markersize(DEFAULT_LEGEND_MARKERSIZE)
    if hasattr(h, "set_alpha"):
      h.set_alpha(1.0)


def main() -> None:
  plot_typo.setup_academic_style(**DEFAULT_STYLE_KW)
  plt.rcParams["axes.linewidth"] = 1.5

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
              / "MISURE_UTILI_CATENA/shaper_compensato_Rpz_T5us_200Hz_medie/waveforms.csv"
          ),
          "run_name": f"impulso_comp_T{t_pulse*1e6:g}us",
          "sim_dir": sim_root / "sim_shaper_compensato",
          "work_dir": script_dir / "sim_batch_shaper_comp",
          "circuit_params": params_comp,
          "exp_label": r"Exp $V_{\mathrm{out}}$ (compensato)",
          "sim_label": rf"Sim $V_\mathrm{{out}}$ ($R_\mathrm{{pz}}= {params_comp["Rpz"]:.3e}$)",
          "res_label": r"$\Delta V_{\mathrm{out}}$ (comp.)",
          "exp_color": COLOR_VOUT_EXP,
          "sim_color": COLOR_VOUT_SIM,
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
          "sim_label": r"Sim $V_{\mathrm{out}}$ (No $R_{\mathrm{pz}}$)",
          "res_label": r"$\Delta V_{\mathrm{out}}$ (under.)",
          "exp_color": COLOR_FIT_1,
          "sim_color": COLOR_VIN_EXP,
          "ylim": (-0.025, 0.155),
      },
  ]

  fig = plt.figure(figsize=(14.0, 14.5))
  gs_outer = gridspec.GridSpec(2, 1, figure=fig, hspace=0.22)
  gs_top = gs_outer[0].subgridspec(2, 1, height_ratios=[2.6, 1.0], hspace=0.0)
  gs_bot = gs_outer[1].subgridspec(2, 1, height_ratios=[2.6, 1.0], hspace=0.0)

  axes_map = {
      "comp": (
          fig.add_subplot(gs_top[0]),
          fig.add_subplot(gs_top[1]),
      ),
      "undershoot": (
          fig.add_subplot(gs_bot[0]),
          fig.add_subplot(gs_bot[1]),
      ),
  }

  for caso in casi:
    exp_csv: Path = caso["exp_csv"]
    run_name: str = caso["run_name"]
    wave_csv = caso["sim_dir"] / "waveforms" / f"{run_name}_waveform.csv"
    ax_main, ax_res = axes_map[caso["key"]]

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
    t_sim_us = np.asarray(t_sim, dtype=float) * 1e6
    ax_main.plot(
        t_sim_us,
        ch_sim["CH2"],
        color=caso["sim_color"],
        lw=2.2,
        label=caso["sim_label"],
        zorder=2,
    )
    t_bounds = [np.asarray(t_sim, dtype=float)]

    has_residuals = False
    res_valid = np.array([], dtype=float)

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
        t_exp_us = np.asarray(t_exp, dtype=float) * 1e6
        ax_main.plot(
            t_exp_us,
            ch_exp[exp_key],
            ".",
            color=caso["exp_color"],
            ms=3.2,
            alpha=0.75,
            label=caso["exp_label"],
            zorder=3,
        )
        t_bounds.append(np.asarray(t_exp, dtype=float))

        exp_col = f"{exp_key}_exp_V"
        if exp_col in df_synced.columns and "CH2_sim_V" in df_synced.columns:
          t_sync_us = df_synced["time_s"].to_numpy(dtype=float) * 1e6
          res_mv = (
              df_synced[exp_col].to_numpy(dtype=float)
              - df_synced["CH2_sim_V"].to_numpy(dtype=float)
          ) * 1e3
          xlim_s = _xlim_from_points(t_bounds)
          mask_win = (t_sync_us >= xlim_s[0] * 1e6) & (
              t_sync_us <= xlim_s[1] * 1e6
          )
          res_valid = res_mv[mask_win & np.isfinite(res_mv)]
          mu_res = (
              float(np.mean(res_valid)) if len(res_valid) else float("nan")
          )
          sig_res = (
              float(np.std(res_valid, ddof=1))
              if len(res_valid) > 1
              else float("nan")
          )

          ax_res.plot(
              t_sync_us,
              res_mv,
              ".",
              color=caso["exp_color"],
              ms=2.8,
              alpha=0.85,
              label=(
                  rf"{caso['res_label']} "
                  rf"($\mu = {mu_res:+.1f}\,\mathrm{{mV}}$, "
                  rf"$\sigma = {sig_res:.1f}\,\mathrm{{mV}}$)"
              ),
              zorder=3,
          )
          if np.isfinite(mu_res):
            ax_res.axhline(
                mu_res, color=caso["exp_color"], ls=":", lw=1.4, zorder=4
            )
          has_residuals = True

    ax_res.axhline(0.0, color="#111111", ls="--", lw=1.0, zorder=1)

    xlim_s = _xlim_from_points(t_bounds)
    xlim_us = (xlim_s[0] * 1e6, xlim_s[1] * 1e6)

    _style_axis(ax_main)
    _style_axis(ax_res)

    ax_main.set_xlim(*xlim_us)
    ax_res.set_xlim(*xlim_us)
    ax_main.tick_params(axis="x", labelbottom=False)
    ax_main.set_ylim(*caso["ylim"])

    if len(res_valid) > 0:
      max_abs_res = max(float(np.max(np.abs(res_valid))), 2.0)
      ylim_res = (-1.30 * max_abs_res, 1.30 * max_abs_res)
    else:
      ylim_res = (-10.0, 10.0)
    ax_res.set_ylim(*ylim_res)
    ax_res.yaxis.set_major_locator(
        ticker.MaxNLocator(nbins=3, symmetric=True, prune="both")
    )

    ax_main.set_ylabel(
        r"$V_{\mathrm{out}}$ $[\mathrm{V}]$",
        fontsize=DEFAULT_STYLE_KW["labelsize"],
    )
    ax_res.set_ylabel(
        r"$\Delta V$ $[\mathrm{mV}]$",
        fontsize=DEFAULT_STYLE_KW["labelsize"],
    )
    ax_res.set_xlabel(
        r"Tempo $t$ $[\mu\mathrm{s}]$",
        fontsize=DEFAULT_STYLE_KW["labelsize"],
    )

    _style_legend(ax_main, loc="upper right")
    if has_residuals:
      _style_legend(ax_res, loc="lower right")

  out_img_dir.mkdir(parents=True, exist_ok=True)
  out_pdf = out_img_dir / f"shaper_comp_vs_undershoot_T{t_pulse*1e6:g}us.png"
  fig.tight_layout(pad=0.25)
  fig.savefig(
      out_pdf, format="png", bbox_inches="tight", pad_inches=0.05, dpi=300
  )
  plt.show()


if __name__ == "__main__":
  main()