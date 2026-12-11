from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import LabPhysicsTools as lpt
import simulazioni_ltspice as slt

try:
  from impostazioni_colori import (
      COLOR_FIT_1,
      COLOR_FIT_2,
      COLOR_VIN_EXP,
      COLOR_VIN_SIM,
      COLOR_VOUT_EXP,
      COLOR_VOUT_SIM,
  )
except ImportError:
  COLOR_VOUT_EXP = "tab:blue"
  COLOR_VOUT_SIM = "#2ca02c"
  COLOR_VIN_EXP = "tab:red"
  COLOR_VIN_SIM = "#2b2b2e"
  COLOR_FIT_1 = "#ff7f0e"
  COLOR_FIT_2 = "#9467bd"

DEFAULT_BASE_DIR = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
)

DEFAULT_STYLE_KW: dict[str, float | int] = {
    "textsize": 22.0,
    "labelsize": 22,
    "ticksize": 18,
    "legendsize": 18,
}

DEFAULT_TICKS_KW: dict[str, float | int] = {
    "major_len": 11,
    "minor_len": 5.5,
    "major_width": 1.8,
    "minor_width": 1.5,
}

DEFAULT_FIG_SIZE: tuple[float, float] = (14.0, 12.0)
DEFAULT_LEGEND_MARKERSIZE: float = 15.0


@dataclass(frozen=True)
class SyncConfig:
  enabled: bool = True
  ref_name: str = "sim"
  channel_ref: str = "CH1"
  channel_sync: str | dict[str, str] = "CH1"
  slope: str = "falling"
  level: float | None = None
  index_ref: int = 0
  anchor_sync: str | int = "nearest"
  t_save_min: float | None = None
  t_save_max: float | None = None
  n_extreme_points: int = 10


def _style_legend_handles(
    leg: plt.Legend,
    markersize: float = DEFAULT_LEGEND_MARKERSIZE,
    linewidth: float | None = None,
) -> None:
  """Uniforma bordo cornice, opacità e dimensione marker/linee della legenda."""
  leg.get_frame().set_linewidth(1.2)
  handles = getattr(leg, "legend_handles", getattr(leg, "legendHandles", []))
  for h in handles:
    if hasattr(h, "set_markersize"):
      cur_ms = h.get_markersize()
      if cur_ms and cur_ms > 0:
        h.set_markersize(markersize)
    if hasattr(h, "set_alpha"):
      h.set_alpha(1.0)
    if linewidth is not None and hasattr(h, "set_linewidth"):
      cur_lw = h.get_linewidth()
      if cur_lw and cur_lw > 0 and (not hasattr(h, "get_marker") or h.get_marker() in ("", "None", None)):
        h.set_linewidth(linewidth)


def extract_waveform(
    df: pd.DataFrame, channel: str = "CH1"
) -> tuple[np.ndarray, np.ndarray]:
  """Estrae tempo e tensione per il canale indicato gestendo varianti colonna."""
  time_candidates = ["time_s", "time", "t"]
  time_col = next((c for c in time_candidates if c in df.columns), None)
  if time_col is None:
    raise KeyError(
        f"Colonna temporale non trovata. Colonne disponibili: {list(df.columns)}"
    )

  ch_upper = channel.upper()
  volt_candidates = [
      f"{channel}_V",
      f"{ch_upper}_V",
      f"V_{channel}_V",
      f"V_{ch_upper}_V",
      f"V({channel})",
      f"V({ch_upper})",
      channel,
      ch_upper,
      f"{channel.lower()}_V",
      f"V_{channel.lower()}_V",
      f"V({channel.lower()})",
      channel.lower(),
  ]
  volt_col = next((c for c in volt_candidates if c in df.columns), None)
  if volt_col is None:
    raise KeyError(
        f"Colonna per '{channel}' non trovata. Colonne disponibili:"
        f" {list(df.columns)}"
    )

  return df[time_col].to_numpy(dtype=float), df[volt_col].to_numpy(dtype=float)


def get_available_channels(df: pd.DataFrame) -> list[str]:
  """Rileva automaticamente i canali di tensione presenti nel DataFrame."""
  channels: list[str] = []
  for col in df.columns:
    if col in {"time_s", "time", "t"}:
      continue
    name = col
    if name.startswith("V_") and name.endswith("_V"):
      name = name[2:-2]
    elif name.endswith("_V"):
      name = name[:-2]
    elif name.startswith("V(") and name.endswith(")"):
      name = name[2:-1]
    name_up = name.upper()
    if name_up not in channels:
      channels.append(name_up)
  return channels


def robust_extrema(y: np.ndarray, n: int = 10) -> tuple[float, float]:
  """Calcola la media degli n punti più bassi e più alti."""
  k = max(1, min(int(n), y.size))
  v_min = float(np.mean(np.partition(y, k - 1)[:k]))
  v_max = float(np.mean(np.partition(y, y.size - k)[-k:]))
  return v_min, v_max


def print_channel_stats(
    file_label: str,
    channel_label: str,
    t: np.ndarray,
    y: np.ndarray,
    n_extreme: int = 10,
) -> None:
  """Stampa statistiche temporali e picco-picco robuste per un canale."""
  v_min, v_max = robust_extrema(y, n=n_extreme)
  print(
      f"{file_label} ({channel_label}): "
      f"t = [{np.min(t):.6g}, {np.max(t):.6g}] s | "
      f"V_min = {v_min:.6g} V, V_max = {v_max:.6g} V, V_pp = {v_max - v_min:.6g} V"
  )


def auto_trigger_level(y: np.ndarray, level: float | None) -> float:
  """Restituisce la soglia esplicita o il punto medio tra estremi robusti."""
  if level is not None:
    return float(level)
  v_min, v_max = robust_extrema(y, n=5)
  return 0.5 * (v_min + v_max)


def compute_shift_dt(
    ref_t: np.ndarray,
    ref_y: np.ndarray,
    sync_t: np.ndarray,
    sync_y: np.ndarray,
    cfg: SyncConfig,
    is_ref: bool,
) -> float:
  """Calcola il ritardo dt da sommare a sync_t per allinearlo a ref_t."""
  if is_ref:
    return 0.0
  if not cfg.enabled:
    return -float(np.min(sync_t))

  lvl_ref = auto_trigger_level(ref_y, cfg.level)
  lvl_sync = auto_trigger_level(sync_y, cfg.level)
  return slt.compute_trigger_dt(
      t_ref=ref_t,
      y_ref=ref_y,
      t_sync=sync_t,
      y_sync=sync_y,
      slope=cfg.slope,
      level_ref=lvl_ref,
      level_sync=lvl_sync,
      index_ref=cfg.index_ref,
      anchor_sync=cfg.anchor_sync,
  )


def synchronize_waveforms(
    waveform_files: dict[str, Path],
    cfg: SyncConfig,
) -> tuple[dict[str, tuple[np.ndarray, dict[str, np.ndarray]]], pd.DataFrame]:
  """Sincronizza più waveform su griglia comune e costruisce un DataFrame."""
  if cfg.ref_name not in waveform_files:
    raise KeyError(
        f"Riferimento '{cfg.ref_name}' assente in {list(waveform_files.keys())}"
    )

  ref_path = waveform_files[cfg.ref_name]
  if not ref_path.exists():
    raise FileNotFoundError(f"File di riferimento non trovato: {ref_path}")

  ref_df = pd.read_csv(ref_path)
  ref_t, ref_y = extract_waveform(ref_df, channel=cfg.channel_ref)

  synced_map: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}

  for name, path in waveform_files.items():
    if not path.exists():
      raise FileNotFoundError(f"File waveform non trovato: {path}")

    df = pd.read_csv(path)
    channels = get_available_channels(df)
    if not channels:
      raise ValueError(f"Nessun canale tensione trovato in {path}")

    ch_trig = (
        cfg.channel_sync[name]
        if isinstance(cfg.channel_sync, dict)
        else cfg.channel_sync
    )
    t_raw, y_trig = extract_waveform(df, channel=ch_trig)

    dt = compute_shift_dt(
        ref_t=ref_t,
        ref_y=ref_y,
        sync_t=t_raw,
        sync_y=y_trig,
        cfg=cfg,
        is_ref=(name == cfg.ref_name),
    )
    t_sync = t_raw + dt
    print(f"[SYNC] {name}: dt = {dt:+.6g} s")

    ch_dict: dict[str, np.ndarray] = {}
    for ch in channels:
      _, y_ch = extract_waveform(df, channel=ch)
      ch_dict[ch] = y_ch
      print_channel_stats(name, ch, t_sync, y_ch, n_extreme=cfg.n_extreme_points)

    synced_map[name] = (t_sync, ch_dict)

  t_grid, _ = synced_map[cfg.ref_name]
  t_ov_min = max(float(np.min(t_s)) for t_s, _ in synced_map.values())
  t_ov_max = min(float(np.max(t_s)) for t_s, _ in synced_map.values())

  t_low = t_ov_min if cfg.t_save_min is None else max(t_ov_min, cfg.t_save_min)
  t_high = t_ov_max if cfg.t_save_max is None else min(t_ov_max, cfg.t_save_max)
  if t_low >= t_high:
    raise ValueError(
        f"Intervallo temporale vuoto: [{t_low:.6g}, {t_high:.6g}] s "
        f"(sovrapposizione: [{t_ov_min:.6g}, {t_ov_max:.6g}] s)."
    )

  mask = (t_grid >= t_low) & (t_grid <= t_high)
  t_common = t_grid[mask]

  out_cols: dict[str, np.ndarray] = {"time_s": t_common}
  for name, (t_s, ch_dict) in synced_map.items():
    if name == cfg.ref_name:
      for ch, y_s in ch_dict.items():
        out_cols[f"{ch}_{name}_V"] = y_s[mask]
    else:
      order = np.argsort(t_s)
      t_unique, unique_idx = np.unique(t_s[order], return_index=True)
      for ch, y_s in ch_dict.items():
        y_unique = y_s[order][unique_idx]
        out_cols[f"{ch}_{name}_V"] = np.interp(t_common, t_unique, y_unique)

  return synced_map, pd.DataFrame(out_cols)


def run_ltspice_circuit(
    asc_candidates: list[Path],
    run_name: str,
    sources: dict[str, str | float],
    circuit_params: dict[str, float],
    directives: str,
    work_dir: Path,
    wave_csv: Path,
    keep_log: bool = True,
) -> tuple[pd.DataFrame, dict[str, float]]:
  """Esegue uno schema .asc in LTspice, salva CSV waveform e legge .log."""
  base_asc_path = next((p for p in asc_candidates if p.exists()), None)
  if base_asc_path is None:
    raise FileNotFoundError(
        "File .asc non trovato in: " + ", ".join(str(p) for p in asc_candidates)
    )

  work_dir.mkdir(parents=True, exist_ok=True)
  wave_csv.parent.mkdir(parents=True, exist_ok=True)

  base_asc = slt.load_and_clean_asc(base_asc_path)
  asc_mod = slt.set_all_voltage_sources(base_asc, sources)
  asc_final = slt.set_param_directives(asc_mod, circuit_params) + directives

  run_asc = work_dir / f"{run_name}.asc"
  run_asc.write_text(asc_final, encoding="utf-8")

  try:
    slt.run_ltspice_batch(run_asc, work_dir)
    df_wave = slt.export_raw_to_csv(work_dir / f"{run_name}.raw", wave_csv)
    log_file = work_dir / f"{run_name}.log"
    meas = slt.parse_meas_log(log_file) if log_file.exists() else {}
  finally:
    slt.cleanup_run_files(run_asc, keep_log=keep_log)

  if work_dir.exists() and not any(work_dir.iterdir()):
    work_dir.rmdir()

  return df_wave, meas


def create_styled_figure(
    figsize: tuple[float, float] = DEFAULT_FIG_SIZE,
    style_kw: dict[str, float | int] | None = None,
    ticks_kw: dict[str, float | int] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
  """Crea figura e asse con stile accademico uniforme."""
  kw = {**DEFAULT_STYLE_KW, **(style_kw or {})}
  tkw = {**DEFAULT_TICKS_KW, **(ticks_kw or {})}
  lpt.plot_typo.setup_academic_style(**kw)
  plt.rcParams["axes.linewidth"] = 1.5
  fig, ax = plt.subplots(figsize=figsize)
  lpt.plot_typo.apply_academic_ticks_and_grid(
      ax, scale_x="linear", scale_y="linear", **tkw
  )
  ax.tick_params(axis="both", which="major", labelsize=kw["ticksize"])
  for spine in ax.spines.values():
    spine.set_linewidth(1.5)
  return fig, ax


def finalize_and_save(
    fig: plt.Figure,
    ax: plt.Axes,
    x_data: np.ndarray,
    output_pdf: Path,
    xlabel_text: str = "Time",
    ylabel: str = r"Voltage $[\mathrm{V}]$",
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    legend_loc: str = "upper right",
    legend_ncol: int = 1,
    style_kw: dict[str, float | int] | None = None,
    show: bool = True,
) -> None:
  """Applica etichette, limiti, legenda uniforme e salva il grafico."""
  kw = {**DEFAULT_STYLE_KW, **(style_kw or {})}
  ax.set_xlabel(
      lpt.plot_typo.format_sci_axis(ax, x_data, xlabel_text, axis="x", unit="s"),
      fontsize=kw["labelsize"],
  )
  ax.set_ylabel(ylabel, fontsize=kw["labelsize"])
  ax.tick_params(axis="both", which="major", labelsize=kw["ticksize"])
  if xlim is not None:
    ax.set_xlim(*xlim)
  if ylim is not None:
    ax.set_ylim(*ylim)

  leg = ax.legend(
      loc=legend_loc,
      fontsize=kw["legendsize"],
      frameon=True,
      fancybox=False,
      facecolor="white",
      edgecolor="black",
      framealpha=1.0,
      borderpad=0.35,
      handlelength=1.5,
      ncol=legend_ncol,
      markerscale=DEFAULT_LEGEND_MARKERSIZE,
  )
  _style_legend_handles(leg, markersize=DEFAULT_LEGEND_MARKERSIZE)

  output_pdf.parent.mkdir(parents=True, exist_ok=True)
  fig.tight_layout()
  fig.savefig(
      output_pdf,
      format="png",
      bbox_inches="tight",
      pad_inches=0.02,
      dpi=300,
  )
  print(f"[OK] Grafico salvato in: {output_pdf}")
  if show:
    plt.show()


def get_time_limits(
    synced_map: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]],
    target_name: str = "exp",
    fallback_name: str = "sim",
) -> tuple[float, float]:
  """Restituisce (t_min, t_max) della traccia target se presente, altrimenti fallback."""
  key = target_name if target_name in synced_map else fallback_name
  t_arr, _ = synced_map[key]
  return float(np.min(t_arr)), float(np.max(t_arr))


def _resolve_pair_color(col_exp: str, col_sim: str, color: str | None) -> str:
  """Seleziona il colore coerente da `impostazioni_colori.py` se non specificato."""
  if color is not None:
    return color
  combined = f"{col_exp}_{col_sim}".lower()
  if "ch2" in combined or "out" in combined or "vout" in combined:
    return COLOR_VOUT_EXP
  if "ch1" in combined or "in" in combined or "vin" in combined:
    return COLOR_VIN_EXP
  return COLOR_VOUT_EXP


def plot_residuals_figure(
    df_synced: pd.DataFrame,
    channel_pairs: list[tuple[str, str, str] | tuple[str, str, str, str]],
    output_pdf: Path,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    legend_loc: str = "upper right",
    style_kw: dict[str, float | int] | None = None,
    ticks_kw: dict[str, float | int] | None = None,
    show: bool = True,
) -> dict[str, dict[str, float]]:
  """Crea e salva una seconda figure con i residui (Exp - Sim) in mV."""
  t_s = df_synced["time_s"].to_numpy(dtype=float)
  if xlim is not None:
    mask_lim = (t_s >= xlim[0]) & (t_s <= xlim[1])
  else:
    mask_lim = np.ones_like(t_s, dtype=bool)

  t_plot = t_s[mask_lim]
  fig, ax = create_styled_figure(style_kw=style_kw, ticks_kw=ticks_kw)
  stats: dict[str, dict[str, float]] = {}

  ax.axhline(0.0, color=COLOR_VIN_SIM, ls="--", lw=1.2, zorder=1)

  for pair in channel_pairs:
    if len(pair) == 4:
      col_exp, col_sim, label_tex, explicit_color = pair
    else:
      col_exp, col_sim, label_tex = pair
      explicit_color = None

    if col_exp not in df_synced.columns or col_sim not in df_synced.columns:
      continue

    line_color = _resolve_pair_color(col_exp, col_sim, explicit_color)
    y_exp = df_synced[col_exp].to_numpy(dtype=float)[mask_lim]
    y_sim = df_synced[col_sim].to_numpy(dtype=float)[mask_lim]
    res_mv = (y_exp - y_sim) * 1e3

    mu = float(np.mean(res_mv))
    sd = float(np.std(res_mv, ddof=1)) if res_mv.size > 1 else 0.0
    rms = float(np.sqrt(np.mean(res_mv**2)))
    max_abs = float(np.max(np.abs(res_mv)))

    stats[label_tex] = {
        "mean_mv": mu,
        "std_mv": sd,
        "rms_mv": rms,
        "max_abs_mv": max_abs,
    }
    print(
        f"[RESIDUI] {label_tex}: mu = {mu:+.2f} mV, sigma = {sd:.2f} mV, "
        f"RMS = {rms:.2f} mV, max|res| = {max_abs:.2f} mV"
    )

    ax.plot(
        t_plot,
        res_mv,
        ".",
        color=line_color,
        ms=3.2,
        alpha=0.8,
        label=(
            rf"{label_tex} ($\mu={mu:+.1f}\,\mathrm{{mV}}$, "
            rf"$\sigma={sd:.1f}\,\mathrm{{mV}}$)"
        ),
        zorder=3,
    )

  finalize_and_save(
      fig=fig,
      ax=ax,
      x_data=t_plot,
      output_pdf=output_pdf,
      ylabel=r"Residuals $V_{\mathrm{exp}} - V_{\mathrm{sim}}$ $[\mathrm{mV}]$",
      xlim=xlim,
      ylim=ylim,
      legend_loc=legend_loc,
      style_kw=style_kw,
      show=show,
  )
  return stats


def get_sim_timing_from_exp(
    exp_csv: Path,
    channel_trig: str = "CH1",
    slope: str = "falling",
    level: float | None = None,
    default_delay: float = 10.0e-6,
    default_stop: float = 140.0e-6,
) -> tuple[float, float]:
  """Restituisce (t_delay, t_stop) per LTspice in modo da coprire tutta la misura."""
  if not exp_csv.exists():
    return default_delay, default_stop

  df_exp = pd.read_csv(exp_csv)
  t_exp, y_exp = extract_waveform(df_exp, channel=channel_trig)
  t_span = float(np.max(t_exp) - np.min(t_exp))

  lvl = auto_trigger_level(y_exp, level)
  crossings = slt.find_trigger_crossings(t_exp, y_exp, slope=slope, level=lvl)
  if len(crossings) == 0:
    return default_delay, max(default_stop, t_span)

  pre_trigger = float(crossings[0] - np.min(t_exp))
  t_delay = max(pre_trigger, 1.0e-6)
  t_stop = t_span * 1.02
  return t_delay, t_stop


def plot_combined_waveform_and_residuals(
    df_synced: pd.DataFrame,
    out_exp_col: str | None,
    in_exp_col: str | None,
    output_pdf: Path,
    xlim: tuple[float, float] | None = None,
    ylim_vout: tuple[float, float] = (-0.02, 0.52),
    ylim_vin: tuple[float, float] = (-1.20, 1.30),
    ylim_res: tuple[float, float] | None = None,
    res_pad_frac: float = 0.20,
    res_min_half_span: float = 6.0,
    show_vin_residuals: bool = True,
    main_legend_loc: str = "upper right",
    res_legend_loc: str = "upper right",
    fit_curves: list[tuple[np.ndarray, np.ndarray, str]] | None = None,
    style_kw: dict[str, float | int] | None = None,
    ticks_kw: dict[str, float | int] | None = None,
    show: bool = False,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes, plt.Axes]]:
  """Crea una figura unica con V_out (sx), V_in (dx, secondo piano) e residui."""
  kw = {**DEFAULT_STYLE_KW, **(style_kw or {})}
  tkw = {**DEFAULT_TICKS_KW, **(ticks_kw or {})}
  lpt.plot_typo.setup_academic_style(**kw)
  plt.rcParams["axes.linewidth"] = 1.5

  label_fs = kw["labelsize"]
  tick_fs = kw["ticksize"]
  legend_fs = kw["legendsize"]

  t_us = df_synced["time_s"].to_numpy(dtype=float) * 1e6
  if xlim is not None:
    x_min_us, x_max_us = xlim[0] * 1e6, xlim[1] * 1e6
  else:
    x_min_us, x_max_us = float(np.nanmin(t_us)), float(np.nanmax(t_us))
  mask_win = (t_us >= x_min_us) & (t_us <= x_max_us)

  fig = plt.figure(figsize=(14, 10.5))
  gs = gridspec.GridSpec(2, 1, height_ratios=[2.8, 1.0])
  gs.update(hspace=0.0)

  ax_vout = fig.add_subplot(gs[0, 0])
  ax_vin_in = ax_vout.twinx()
  ax_vin_out = ax_vout.twinx()
  ax_res = fig.add_subplot(gs[1, 0], sharex=ax_vout)

  ax_vin_in.set_zorder(1)
  ax_vin_out.set_zorder(2)
  ax_vout.set_zorder(3)
  ax_vout.patch.set_visible(False)
  ax_vin_out.patch.set_visible(False)
  ax_vout.spines["right"].set_visible(False)

  handles_main = []
  labels_main = []

  # --- Asse destro: V_in ---
  if in_exp_col is not None and in_exp_col in df_synced.columns:
    (h_in_exp,) = ax_vin_in.plot(
        t_us,
        df_synced[in_exp_col].to_numpy(dtype=float),
        ".",
        color=COLOR_VIN_EXP,
        ms=2,
        rasterized=False,
        label=r"Exp $V_{\mathrm{in}}$ (dx)",
        zorder=2,
    )
    handles_main.append(h_in_exp)
    labels_main.append(r"Exp $V_{\mathrm{in}}$ (dx)")

  if "CH1_sim_V" in df_synced.columns:
    (h_in_sim,) = ax_vin_in.plot(
        t_us,
        df_synced["CH1_sim_V"].to_numpy(dtype=float),
        "-",
        color=COLOR_VIN_SIM,
        lw=1.8,
        label=r"Sim $V_{\mathrm{in}}$ (dx)",
        zorder=1,
    )
    handles_main.append(h_in_sim)
    labels_main.append(r"Sim $V_{\mathrm{in}}$ (dx)")

  # --- Asse sinistro: V_out ---
  if out_exp_col is not None and out_exp_col in df_synced.columns:
    (h_out_exp,) = ax_vout.plot(
        t_us,
        df_synced[out_exp_col].to_numpy(dtype=float),
        ".",
        color=COLOR_VOUT_EXP,
        ms=2,
        rasterized=False,
        alpha=0.5,
        label=r"Exp $V_{\mathrm{out}}$",
        zorder=2,
    )
    handles_main.append(h_out_exp)
    labels_main.append(r"Exp $V_{\mathrm{out}}$")

  if "CH2_sim_V" in df_synced.columns:
    (h_out_sim,) = ax_vout.plot(
        t_us,
        df_synced["CH2_sim_V"].to_numpy(dtype=float),
        "-",
        color=COLOR_VOUT_SIM,
        lw=2.2,
        label=r"Sim $V_{\mathrm{out}}$",
        zorder=1,
    )
    handles_main.append(h_out_sim)
    labels_main.append(r"Sim $V_{\mathrm{out}}$")

  # --- Curve di fit opzionali (fino a 2 colori dedicati) ---
  fit_palette = (COLOR_FIT_1, COLOR_FIT_2)
  if fit_curves:
    for idx, (t_fit, y_fit, fit_label) in enumerate(fit_curves[:2]):
      (h_fit,) = ax_vout.plot(
          np.asarray(t_fit, dtype=float) * 1e6,
          np.asarray(y_fit, dtype=float),
          "--",
          color=fit_palette[idx],
          lw=2.2,
          label=fit_label,
          zorder=4,
      )
      handles_main.append(h_fit)
      labels_main.append(fit_label)

  # --- Pannello inferiore: Residui ---
  dv_out_valid = np.array([], dtype=float)
  if (
      show_vin_residuals
      and in_exp_col is not None
      and in_exp_col in df_synced.columns
      and "CH1_sim_V" in df_synced.columns
  ):
    dv_in_mv = (
        df_synced[in_exp_col].to_numpy(dtype=float)
        - df_synced["CH1_sim_V"].to_numpy(dtype=float)
    ) * 1e3
    dv_in_valid = dv_in_mv[mask_win & np.isfinite(dv_in_mv)]
    mu_in = float(np.mean(dv_in_valid)) if len(dv_in_valid) else float("nan")
    sig_in = (
        float(np.std(dv_in_valid, ddof=1))
        if len(dv_in_valid) > 1
        else float("nan")
    )

    ax_res.plot(
        t_us,
        dv_in_mv,
        ".",
        color=COLOR_VIN_EXP,
        ms=2.3,
        clip_on=True,
        rasterized=False,
        label=(
            rf"$\Delta V_{{\mathrm{{in}}}}$ "
            rf"($\mu = {mu_in:+.1f}\,\mathrm{{mV}}$, $\sigma = {sig_in:.1f}\,\mathrm{{mV}}$)"
        ),
        zorder=1,
    )

  if (
      out_exp_col is not None
      and out_exp_col in df_synced.columns
      and "CH2_sim_V" in df_synced.columns
  ):
    dv_out_mv = (
        df_synced[out_exp_col].to_numpy(dtype=float)
        - df_synced["CH2_sim_V"].to_numpy(dtype=float)
    ) * 1e3
    dv_out_valid = dv_out_mv[mask_win & np.isfinite(dv_out_mv)]
    mu_out = float(np.mean(dv_out_valid)) if len(dv_out_valid) else float("nan")
    sig_out = (
        float(np.std(dv_out_valid, ddof=1))
        if len(dv_out_valid) > 1
        else float("nan")
    )

    ax_res.plot(
        t_us,
        dv_out_mv,
        ".",
        color=COLOR_VOUT_EXP,
        ms=2.5,
        rasterized=False,
        label=(
            rf"$\Delta V_{{\mathrm{{out}}}}$ "
            rf"($\mu = {mu_out:+.1f}\,\mathrm{{mV}}$, $\sigma = {sig_out:.1f}\,\mathrm{{mV}}$)"
        ),
        zorder=3,
    )
    ax_res.axhline(0.0, color=COLOR_VIN_SIM, ls="--", lw=0.8, zorder=0)
    if np.isfinite(mu_out):
      ax_res.axhline(mu_out, color=COLOR_VOUT_EXP, ls=":", lw=1.4, zorder=4)

  lpt.plot_typo.apply_academic_ticks_and_grid(
      ax_vout,
      scale_x="linear",
      scale_y="linear",
      **tkw,
  )
  lpt.plot_typo.apply_academic_ticks_and_grid(
      ax_res,
      scale_x="linear",
      scale_y="linear",
      **tkw,
  )

  for spine in (*ax_vout.spines.values(), *ax_res.spines.values()):
    spine.set_linewidth(1.5)

  if ylim_res is None:
    if len(dv_out_valid) > 0:
      r_min = float(np.min(dv_out_valid))
      r_max = float(np.max(dv_out_valid))
      span = max(r_max - r_min, 2.0 * res_min_half_span)
      pad = res_pad_frac * span
      ylim_res_eff = (r_min - pad, r_max + pad)
    else:
      ylim_res_eff = (-res_min_half_span, res_min_half_span)
  else:
    ylim_res_eff = ylim_res

  for ax_x in (ax_vout, ax_vin_in, ax_vin_out, ax_res):
    ax_x.margins(x=0.0)
    if xlim is not None:
      ax_x.set_xlim(x_min_us, x_max_us)

  ax_vout.tick_params(axis="x", labelbottom=False)
  ax_vout.set_ylim(*ylim_vout)
  ax_vin_in.set_ylim(*ylim_vin)
  ax_vin_out.set_ylim(*ylim_vin)
  ax_res.set_ylim(*ylim_res_eff)

  ax_vout.yaxis.set_major_locator(ticker.LinearLocator(numticks=6))
  ax_vout.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))

  for ax_r in (ax_vin_in, ax_vin_out):
    ax_r.yaxis.set_major_locator(ticker.LinearLocator(numticks=6))
    ax_r.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))

  ax_res.yaxis.set_major_locator(ticker.AutoLocator())
  ax_res.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))

  y_vout_lo = ylim_vout[0]
  y_res_hi = ylim_res_eff[1]

  def _fmt_vout(val: float, _pos: int) -> str:
    if np.isclose(val, y_vout_lo, atol=1e-6):
      return ""
    return f"{val:.2f}".rstrip("0").rstrip(".")

  def _fmt_res(val: float, _pos: int) -> str:
    if np.isclose(val, y_res_hi, atol=1e-6):
      return ""
    return f"{val:g}"

  ax_vout.yaxis.set_major_formatter(ticker.FuncFormatter(_fmt_vout))
  ax_res.yaxis.set_major_formatter(ticker.FuncFormatter(_fmt_res))

  ax_vout.tick_params(
      axis="y",
      which="major",
      left=True,
      right=False,
      labelsize=tick_fs,
      colors=COLOR_VOUT_EXP,
  )
  ax_vout.tick_params(
      axis="y",
      which="minor",
      left=True,
      right=False,
      colors=COLOR_VOUT_EXP,
  )
  ax_vout.spines["left"].set_color(COLOR_VOUT_EXP)
  ax_vout.spines["left"].set_linewidth(1.8)
  ax_vout.set_ylabel(
      r"$V_{\mathrm{out}}$ $[\mathrm{V}]$",
      color=COLOR_VOUT_EXP,
      fontsize=label_fs,
  )

  ax_vin_in.tick_params(
      axis="y",
      which="major",
      left=False,
      right=True,
      labelleft=False,
      labelright=True,
      direction="in",
      length=tkw["major_len"] * 0.75,
      width=tkw["major_width"],
      pad=15,
      labelsize=tick_fs,
      colors=COLOR_VIN_EXP,
  )
  ax_vin_in.tick_params(
      axis="y",
      which="minor",
      left=False,
      right=True,
      labelleft=False,
      labelright=False,
      direction="in",
      length=tkw["minor_len"] * 0.75,
      width=tkw["minor_width"],
      colors=COLOR_VIN_EXP,
  )
  ax_vin_out.tick_params(
      axis="y",
      which="major",
      left=False,
      right=True,
      labelleft=False,
      labelright=False,
      direction="out",
      length=tkw["major_len"] * 0.65,
      width=tkw["major_width"],
      colors=COLOR_VIN_EXP,
  )
  ax_vin_out.tick_params(
      axis="y",
      which="minor",
      left=False,
      right=True,
      labelleft=False,
      labelright=False,
      direction="out",
      length=tkw["minor_len"] * 0.75,
      width=tkw["minor_width"],
      colors=COLOR_VIN_EXP,
  )
  for ax_r in (ax_vin_in, ax_vin_out):
    ax_r.spines["right"].set_color(COLOR_VIN_EXP)
    ax_r.spines["right"].set_linewidth(1.8)
  ax_vin_in.set_ylabel(
      r"$V_{\mathrm{in}}$ $[\mathrm{V}]$",
      color=COLOR_VIN_EXP,
      fontsize=label_fs,
      rotation=270,
      va="center",
      labelpad=22,
  )
  ax_res.tick_params(axis="both", which="major", labelsize=tick_fs)
  ax_res.set_ylabel(r"$\Delta V$ $[\mathrm{mV}]$", fontsize=label_fs)
  ax_res.set_xlabel(r"Tempo $t$ $[\mu\mathrm{s}]$", fontsize=label_fs)

  if handles_main:
    leg_main = ax_vout.legend(
        handles_main,
        labels_main,
        loc=main_legend_loc,
        fontsize=legend_fs,
        ncol=2,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="black",
        framealpha=1.0,
        borderpad=0.4,
        handlelength=1.8,
        columnspacing=1.0,
        markerscale=DEFAULT_LEGEND_MARKERSIZE,
    )
    _style_legend_handles(
        leg_main, markersize=DEFAULT_LEGEND_MARKERSIZE, linewidth=2.8
    )

  if ax_res.get_legend_handles_labels()[0]:
    leg_res = ax_res.legend(
        loc=res_legend_loc,
        fontsize=legend_fs,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="black",
        framealpha=0.95,
        borderpad=0.35,
        handlelength=1.6,
        markerscale=DEFAULT_LEGEND_MARKERSIZE,
    )
    _style_legend_handles(leg_res, markersize=DEFAULT_LEGEND_MARKERSIZE)

  output_pdf.parent.mkdir(parents=True, exist_ok=True)
  fig.tight_layout(pad=0.25)
  fig.savefig(
      output_pdf,
      format="png",
      bbox_inches="tight",
      pad_inches=0.05,
      dpi=300,
  )
  if show:
    plt.show()

  return fig, (ax_vout, ax_vin_in, ax_res)