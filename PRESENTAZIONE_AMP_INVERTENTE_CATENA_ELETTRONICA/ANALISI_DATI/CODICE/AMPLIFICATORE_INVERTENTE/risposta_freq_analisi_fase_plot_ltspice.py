from __future__ import annotations

from pathlib import Path
import re
import LabPhysicsTools as lpt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from simulazioni_ltspice import (
    cleanup_run_files,
    export_raw_to_csv,
    load_and_clean_asc,
    run_ltspice_batch,
    set_voltage_sources,
)

# ================= CONFIGURAZIONE =================
circuit_name = "amplificatore_invertente"
param_cp_name = "Cp"  # nel condensatore dello schema .asc deve esserci {Cp}
cp_pf = 0.0  # capacità parassita in pF da passare a LTspice
cp_tag = f"{cp_pf:g}pF".replace(".", "p")
sim_tag = f"sim_2polo_478kHz_OpAmp3_{cp_tag}"

# Parametri di ingresso/alimentazione coerenti con sim_amp_inv_freq.py
freq_hz = 478.0e3
vin_pp_exp = 1.02
v_pos = 14.94
v_neg = -14.938
phase_deg = 0.0
num_periods = 8.0
steps_per_period = 300

# File sperimentale dell'oscilloscopio (es. ALL0031/waveforms.csv)
exp_wave_csv = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "MISURE_UTILI_AMP_INV/ALL0031/waveforms.csv"
)
col_exp_t = "time_s"
col_exp_in = "CH1_V"
col_exp_out = "CH2_V"

# Nomi delle tracce esportate da LTspice
lt_var_in = "V(CH1)"
lt_var_out = "V(CH2)"

MARKER_SIZE = 6
# ==================================================


def set_param_directive(asc_text: str, param_name: str, value_si: float) -> str:
  """Aggiorna o aggiunge una direttiva `.param <param_name> = <valore>` nell'ASC."""
  pattern = re.compile(
      rf"^(\s*TEXT\s+[^\r\n]*!\.param\s+{re.escape(param_name)}\s*=).*$",
      flags=re.MULTILINE | re.IGNORECASE,
  )
  new_line = rf"\g<1>{value_si:.6e}"
  if pattern.search(asc_text):
    return pattern.sub(new_line, asc_text, count=1)
  return asc_text + f"\nTEXT -336 190 Left 2 !.param {param_name}={value_si:.6e}\n"


def escape_tex_text(text: str) -> str:
  """Protegge i caratteri speciali di base per il rendering LaTeX."""
  return text.replace("\\", r"\textbackslash{}").replace("_", r"\_")


def run_ltspice_1pole_transient(
    base_asc: str,
    work_dir: Path,
    out_wave_csv: Path,
    freq: float,
    vin_pp: float,
    v_pos_val: float,
    v_neg_val: float,
    phase_d: float,
    cp_val_pf: float,
    cp_param_name: str = "Cp",
) -> pd.DataFrame:
  """Esegue .tran in LTspice impostando {Cp} ed esporta il CSV."""
  periodo = 1.0 / freq
  t_start = 0.0
  t_stop = num_periods * periodo
  dt_max = periodo / steps_per_period
  v_amp = vin_pp / 2.0
  vg_expr = f"SINE(0 {v_amp:.6g} {freq:g} 0 0 {phase_d:g})"
  cp_val_f = float(cp_val_pf) * 1e-12

  asc_mod = set_voltage_sources(
      base_asc, vg=vg_expr, v_pos=v_pos_val, v_neg=v_neg_val
  )
  asc_mod = set_param_directive(asc_mod, cp_param_name, cp_val_f)

  directives = (
      f"\nTEXT -336 220 Left 2 !.options plotwinsize=0\n"
      f"TEXT -336 250 Left 2 !.save {lt_var_in} {lt_var_out}\n"
      f"TEXT -336 280 Left 2 !.tran {t_start:.6e} {t_stop:.6e} 0 {dt_max:.6e}\n"
  )

  run_asc = work_dir / f"{sim_tag}.asc"
  run_asc.write_text(asc_mod + directives, encoding="utf-8")

  try:
    run_ltspice_batch(run_asc, work_dir)
    raw_file = work_dir / f"{sim_tag}.raw"
    if not raw_file.exists():
      raise FileNotFoundError(f"File .raw non generato: {raw_file}")
    export_raw_to_csv(raw_file, out_wave_csv)
  finally:
    cleanup_run_files(run_asc, keep_log=False)

  return pd.read_csv(out_wave_csv)


def align_by_input_channel(
    t_exp: np.ndarray,
    v_exp_in: np.ndarray,
    v_exp_out: np.ndarray,
    t_sim: np.ndarray,
    v_sim_in: np.ndarray,
    v_sim_out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
  """Allinea la simulazione all'asse temporale sperimentale usando il canale d'ingresso (CH1)."""
  exp_in_ac = v_exp_in - np.mean(v_exp_in)
  sim_in_ac = v_sim_in - np.mean(v_sim_in)

  periodo = 1.0 / freq_hz
  t_steady_start = t_sim[0] + 3.0 * periodo

  def loss_dt(dt_shift: float) -> float:
    t_query = t_exp - dt_shift
    valid = (t_query >= t_steady_start) & (t_query <= t_sim[-1])
    if np.count_nonzero(valid) < 10:
      return 1e9
    sim_interp = np.interp(t_query[valid], t_sim, sim_in_ac)
    diff = exp_in_ac[valid] - sim_interp
    return float(np.mean(diff**2))

  dt_min = float(np.min(t_exp) - t_steady_start) - periodo
  dt_max = dt_min + periodo

  res = minimize_scalar(
      loss_dt,
      bounds=(dt_min, dt_max),
      method="bounded",
      options={"xatol": 1e-13, "maxiter": 200},
  )
  best_dt = float(res.x)

  t_query = t_exp - best_dt
  in_bounds = (t_query >= t_steady_start) & (t_query <= t_sim[-1])

  t_sync = t_exp[in_bounds]
  v_sim_in_sync = np.interp(t_query[in_bounds], t_sim, v_sim_in)
  v_sim_out_sync = np.interp(t_query[in_bounds], t_sim, v_sim_out)

  return (
      t_sync,
      v_sim_in_sync,
      v_sim_out_sync,
      best_dt,
  )


def plot_waveform_with_bounds(
    ax: plt.Axes,
    t: np.ndarray,
    y: np.ndarray,
    label_prefix: str,
    color: str,
    s: float = MARKER_SIZE,
) -> None:
  """Scatter di una forma d'onda con V_pp in legenda e rette di max/min."""
  y_max = float(np.max(y))
  y_min = float(np.min(y))
  v_pp = abs(y_max - y_min)
  safe_prefix = escape_tex_text(label_prefix)

  ax.scatter(
      t,
      y,
      color=color,
      s=s,
      rasterized=True,
      label=(
          f"{safe_prefix}: "
          + rf"$V_{{\mathrm{{pp}}}} = {v_pp:.4g}\,\mathrm{{V}}$"
      ),
      marker=".",
  )
  ax.axhline(y_max, color=color, linestyle="--", linewidth=1.0, alpha=0.85)
  ax.axhline(y_min, color=color, linestyle="--", linewidth=1.0, alpha=0.85)
  print(f"{safe_prefix}: V_pp = {v_pp:.4g} V, max = {y_max:.4g} V, min = {y_min:.4g} V")


def plot_residual_figure(
    t: np.ndarray,
    residual: np.ndarray,
    title_label: str,
    ylabel_tex: str,
    color: str = "#1f77b4",
    save_name: str = "residual_plot",
) -> plt.Figure:
  """Crea uno scatter dei residui con media e banda ±1 std."""
  mean_res = float(np.mean(residual))
  std_res = float(np.std(residual, ddof=1))

  fig = plt.figure(figsize=(16, 10))
  ax = fig.add_subplot()

  ax.axhline(0.0, color="#444444", linestyle=":", linewidth=1.1, label="Zero")
  ax.scatter(
      t,
      residual,
      color=color,
      s=MARKER_SIZE,
      rasterized=True,
      label=(
          rf"Residuo ($\mu = {mean_res:+.4g}\,\mathrm{{V}}$, "
          rf"$\sigma = {std_res:.4g}\,\mathrm{{V}}$)"
      ),
  )
  ax.axhline(
      mean_res,
      color="#d62728",
      linestyle="--",
      linewidth=1.1,
      label=rf"Media $= {mean_res:+.4g}\,\mathrm{{V}}$",
  )
  ax.axhspan(
      mean_res - std_res,
      mean_res + std_res,
      color=color,
      alpha=0.14,
      label=r"$\mu \pm 1\sigma$",
  )

  ax.set_xlabel(r"Time $[\mathrm{s}]$")
  ax.set_ylabel(ylabel_tex)
  ax.set_title(escape_tex_text(title_label))
  ax.legend(loc="best", frameon=True, markerscale=3)
  lpt.plot_typo.apply_academic_ticks_and_grid(ax)
  fig.tight_layout()
  fig.savefig(f"waveforms_synced_{save_name}.pdf", dpi=300, bbox_inches="tight")
  return fig


def main() -> None:
  lpt.plot_typo.setup_academic_style(
      textsize=16, legendsize=14, labelsize=14, ticksize=12
  )

  if not exp_wave_csv.exists():
    raise FileNotFoundError(f"CSV sperimentale non trovato: {exp_wave_csv}")

  script_dir = Path(__file__).resolve().parent
  base_asc_path = script_dir.parent / "SIMULAZIONI" / f"{circuit_name}.asc"
  if not base_asc_path.exists():
    raise FileNotFoundError(f"File .asc non trovato: {base_asc_path}")

  base_asc = load_and_clean_asc(base_asc_path)
  work_dir = script_dir / f"sim_batch_{sim_tag}"
  out_dir = script_dir.parent / "SIMULAZIONI" / sim_tag
  work_dir.mkdir(parents=True, exist_ok=True)
  out_dir.mkdir(parents=True, exist_ok=True)
  sim_wave_csv = out_dir / f"{sim_tag}_waveform.csv"

  df_sim = run_ltspice_1pole_transient(
      base_asc=base_asc,
      work_dir=work_dir,
      out_wave_csv=sim_wave_csv,
      freq=freq_hz,
      vin_pp=vin_pp_exp,
      v_pos_val=v_pos,
      v_neg_val=v_neg,
      phase_d=phase_deg,
      cp_val_pf=cp_pf,
      cp_param_name=param_cp_name,
  )
  if work_dir.exists() and not any(work_dir.iterdir()):
    work_dir.rmdir()

  df_exp = pd.read_csv(exp_wave_csv)
  t_exp = df_exp[col_exp_t].to_numpy(dtype=float)
  v_exp_in = df_exp[col_exp_in].to_numpy(dtype=float)
  v_exp_out = df_exp[col_exp_out].to_numpy(dtype=float)

  time_col_sim = "time" if "time" in df_sim.columns else df_sim.columns[0]
  t_sim = df_sim[time_col_sim].to_numpy(dtype=float)

  def pick_col(df_in: pd.DataFrame, target: str, fallback_idx: int) -> str:
    if target in df_in.columns:
      return target
    stripped = target.replace("V(", "").replace(")", "")
    for c in df_in.columns:
      if c.lower() == target.lower() or c.lower() == stripped.lower():
        return c
    return df_in.columns[fallback_idx]

  c_sim_in = pick_col(df_sim, lt_var_in, 1)
  c_sim_out = pick_col(df_sim, lt_var_out, 2)
  v_sim_in = df_sim[c_sim_in].to_numpy(dtype=float)
  v_sim_out = df_sim[c_sim_out].to_numpy(dtype=float)

  t_sync, y_sim_in, y_sim_out, best_dt = align_by_input_channel(
      t_exp=t_exp,
      v_exp_in=v_exp_in,
      v_exp_out=v_exp_out,
      t_sim=t_sim,
      v_sim_in=v_sim_in,
      v_sim_out=v_sim_out,
  )

  mask_sync = np.isin(t_exp, t_sync)
  y_exp_in = v_exp_in[mask_sync]
  y_exp_out = v_exp_out[mask_sync]

  res_in = y_exp_in - y_sim_in
  res_out = y_exp_out - y_sim_out

  print(f"\n=== Allineamento su canale d'ingresso ({col_exp_in}) | Cp = {cp_pf:g} pF ===")
  print(f"Shift temporale applicato dt = {best_dt*1e9:+.3f} ns")
  print(
      f"  Residui IN  (exp - sim): mean = {np.mean(res_in):+.5f} V, "
      f"std = {np.std(res_in, ddof=1):.5f} V, "
      f"min = {np.min(res_in):+.5f} V, max = {np.max(res_in):+.5f} V"
  )
  print(
      f"  Residui OUT (exp - sim): mean = {np.mean(res_out):+.5f} V, "
      f"std = {np.std(res_out, ddof=1):.5f} V, "
      f"min = {np.min(res_out):+.5f} V, max = {np.max(res_out):+.5f} V"
  )

  out_sync_csv = out_dir / f"{sim_tag}_synced.csv"
  pd.DataFrame({
      "time_s": t_sync,
      "sim_in_V": y_sim_in,
      "sim_out_V": y_sim_out,
      "exp_in_V": y_exp_in,
      "exp_out_V": y_exp_out,
      "res_in_V": res_in,
      "res_out_V": res_out,
  }).to_csv(out_sync_csv, index=False)

  fig_waves = plt.figure(figsize=(16, 10))
  ax_waves = fig_waves.add_subplot()

  plot_waveform_with_bounds(
      ax_waves, t_sync, y_sim_in,
      label_prefix=f"Sim IN ({c_sim_in})", color="#1f77b4", s=3
  )
  plot_waveform_with_bounds(
      ax_waves, t_sync, y_sim_out,
      label_prefix=f"Sim OUT ({c_sim_out})", color="#ff7f0e", s=3
  )
  plot_waveform_with_bounds(
      ax_waves, t_sync, y_exp_out,
      label_prefix=f"Exp OUT ({col_exp_out})", color="#2ca02c", s=3
  )
  plot_waveform_with_bounds(
      ax_waves, t_sync, y_exp_in,
      label_prefix=f"Exp IN ({col_exp_in})", color="#d62728", s=3
  )

  ax_waves.set_xlabel(r"Time $[\mathrm{s}]$")
  ax_waves.set_ylabel(r"Voltage $[\mathrm{V}]$")
  ax_waves.set_title(escape_tex_text(f"Forme d'onda sincronizzate (all. CH1) - {sim_tag}"))
  ax_waves.legend(loc="best", frameon=True, markerscale=3)
  lpt.plot_typo.apply_academic_ticks_and_grid(ax_waves)
  fig_waves.tight_layout()
  fig_waves.savefig(f"waveforms_synced_{sim_tag}.pdf", dpi=300, bbox_inches="tight")

  plot_residual_figure(
      t=t_sync,
      residual=res_in,
      title_label=f"Residui Ingresso (Exp - Sim) - {sim_tag}",
      ylabel_tex=r"$V_{\mathrm{in,exp}} - V_{\mathrm{in,sim}}\ [\mathrm{V}]$",
      color="#1f77b4",
      save_name=f"residual_plot_in_{sim_tag}",
  )

  plot_residual_figure(
      t=t_sync,
      residual=res_out,
      title_label=f"Residui Uscita (Exp - Sim) - {sim_tag}",
      ylabel_tex=r"$V_{\mathrm{out,exp}} - V_{\mathrm{out,sim}}\ [\mathrm{V}]$",
      color="#2ca02c",
      save_name=f"residual_plot_out_{sim_tag}",
  )

  plt.show()


if __name__ == "__main__":
  main()