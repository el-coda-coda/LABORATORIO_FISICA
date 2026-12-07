from __future__ import annotations

from pathlib import Path
import LabPhysicsTools as lpt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ================= CONFIGURAZIONE =================
synced_dir = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "ANALISI_DATI/SIMULAZIONI/sim_amp_inv_vtc/waveforms_synced"
)

# Dizionario: etichetta -> (percorso CSV, col_sim_in, col_sim_out, col_exp_in, col_exp_out)
datasets: dict[str, tuple[Path, str, str, str, str]] = {
    "amplificazione_normale": (
        synced_dir / "amplificatore_invertente_amplificazione_normale_sim_osc_sync.csv",
        "CH1_vtc_15_waveform_V",
        "CH2_vtc_15_waveform_V",
        "CH2_amplificazione_normale_V",
        "CH1_amplificazione_normale_V",
    ),
    "clipping_29V_1000Hz": (
        synced_dir / "amplificatore_invertente_clipping_29V_1000Hz_sim_osc_sync.csv",
        "CH1_vtc_14_waveform_V",
        "CH2_vtc_14_waveform_V",
        "CH2_clipping_29V_1000Hz_V",
        "CH1_clipping_29V_1000Hz_V",
    ),
}

# Seleziona quale dataset plottare (oppure itera su datasets.items() per farli tutti)
ACTIVE_DATASET = "amplificazione_normale"  # "amplificazione_normale" o "clipping_29V_1000Hz"
#ACTIVE_DATASET = "clipping_29V_1000Hz"  # "amplificazione_normale" o "clipping_29V_1000Hz"
# Dimensione dei punti negli scatter
MARKER_SIZE = 6
# ==================================================


def escape_tex_text(text: str) -> str:
  """Protegge i caratteri speciali di base per il rendering LaTeX."""
  return text.replace("\\", r"\textbackslash{}").replace("_", r"\_")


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
      rasterized=True,  # PDF più leggero con molti punti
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


def analyze_and_plot(
    name: str,
    csv_path: Path,
    col_sim_in: str,
    col_sim_out: str,
    col_exp_in: str,
    col_exp_out: str,
) -> None:
  if not csv_path.exists():
    raise FileNotFoundError(f"File non trovato: {csv_path}")

  df = pd.read_csv(csv_path)
  t = df["time_s"].to_numpy(dtype=float)

  y_sim_in = df[col_sim_in].to_numpy(dtype=float)
  y_sim_out = df[col_sim_out].to_numpy(dtype=float)
  y_exp_in = df[col_exp_in].to_numpy(dtype=float)
  y_exp_out = df[col_exp_out].to_numpy(dtype=float)

  res_in = y_exp_in - y_sim_in
  res_out = y_exp_out - y_sim_out

  print(f"=== {name} ===")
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

  # 1. Scatter forme d'onda sovrapposte
  fig_waves = plt.figure(figsize=(16, 10))
  ax_waves = fig_waves.add_subplot()

  plot_waveform_with_bounds(
      ax_waves, t, y_sim_in,
      label_prefix=f"Sim IN ({col_sim_in})", color="#1f77b4", s=3
  )
  plot_waveform_with_bounds(
      ax_waves, t, y_sim_out,
      label_prefix=f"Sim OUT ({col_sim_out})", color="#ff7f0e", s=3
  )
  plot_waveform_with_bounds(
      ax_waves, t, y_exp_out,
      label_prefix=f"Exp OUT ({col_exp_out})", color="#2ca02c", s=3
  )
  plot_waveform_with_bounds(
      ax_waves, t, y_exp_in,
      label_prefix=f"Exp IN ({col_exp_in})", color="#d62728", s=3
  )

  ax_waves.set_xlabel(r"Time $[\mathrm{s}]$")
  ax_waves.set_ylabel(r"Voltage $[\mathrm{V}]$")
  ax_waves.set_title(escape_tex_text(f"Forme d'onda sincronizzate - {name}"))
  ax_waves.legend(loc="best", frameon=True, markerscale=3)
  lpt.plot_typo.apply_academic_ticks_and_grid(ax_waves)
  fig_waves.tight_layout()
  fig_waves.savefig(f"waveforms_synced_{name}.pdf", dpi=300, bbox_inches="tight")

  # 2. Scatter residui dell'ingresso
  plot_residual_figure(
      t=t,
      residual=res_in,
      title_label=f"Residui Ingresso (Exp - Sim) - {name}",
      ylabel_tex=r"$V_{\mathrm{in,exp}} - V_{\mathrm{in,sim}}\ [\mathrm{V}]$",
      color="#1f77b4",
      save_name=f"residual_plot_in_{name}",
  )

  # 3. Scatter residui dell'uscita
  plot_residual_figure(
      t=t,
      residual=res_out,
      title_label=f"Residui Uscita (Exp - Sim) - {name}",
      ylabel_tex=r"$V_{\mathrm{out,exp}} - V_{\mathrm{out,sim}}\ [\mathrm{V}]$",
      color="#2ca02c",
      save_name=f"residual_plot_out_{name}",
  )


def main() -> None:
  lpt.plot_typo.setup_academic_style(textsize=16, legendsize=14, labelsize=14, ticksize=12)

  if ACTIVE_DATASET not in datasets:
    raise KeyError(
        f"Dataset '{ACTIVE_DATASET}' non trovato. Disponibili:"
        f" {list(datasets.keys())}"
    )

  csv_path, c_sim_in, c_sim_out, c_exp_in, c_exp_out = datasets[ACTIVE_DATASET]
  analyze_and_plot(
      name=ACTIVE_DATASET,
      csv_path=csv_path,
      col_sim_in=c_sim_in,
      col_sim_out=c_sim_out,
      col_exp_in=c_exp_in,
      col_exp_out=c_exp_out,
  )
  plt.show()


if __name__ == "__main__":
  main()