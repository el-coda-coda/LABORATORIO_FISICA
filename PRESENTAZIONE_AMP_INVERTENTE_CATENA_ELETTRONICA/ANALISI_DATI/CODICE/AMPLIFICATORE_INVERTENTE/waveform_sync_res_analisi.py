from __future__ import annotations

from pathlib import Path
import LabPhysicsTools as lpt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ================= CONFIGURAZIONE =================
default_folder = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
)

synced_dir = (
    default_folder
    / "ANALISI_DATI/SIMULAZIONI/sim_amp_inv_vtc/waveforms_synced"
)
output_dir = default_folder / "PRESENTAZIONE/IMMAGINI"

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
    "freq_taglio": (
            synced_dir / "amplificatore_invertente_freq_taglio_sim_osc_sync.csv",
            "CH1_freq_16_waveform_V",
            "CH2_freq_16_waveform_V",
            "CH1_freq_taglio_V",
            "CH2_freq_taglio_V",
        ),
}

ACTIVE_DATASET = "freq_taglio"  # "amplificazione_normale" o "clipping_29V_1000Hz"
MARKER_SIZE = 14
HLINE_WIDTH = 1.8
N_EXTREME_POINTS = 12

# Stile coerente con waveform_ltspice_plot_2.py
plt.rcParams["axes.linewidth"] = 1.5
FIG_SIZE = (14, 12)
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
# ==================================================


def escape_tex_text(text: str) -> str:
  """Protegge i caratteri speciali di base per il rendering LaTeX."""
  return text.replace("\\", r"\textbackslash{}").replace("_", r"\_")


def robust_extrema(y: np.ndarray, n: int = N_EXTREME_POINTS) -> tuple[float, float]:
  """Calcola la media degli n punti più bassi e degli n punti più alti."""
  k = max(1, min(int(n), y.size))
  y_min = float(np.mean(np.partition(y, k - 1)[:k]))
  y_max = float(np.mean(np.partition(y, y.size - k)[-k:]))
  return y_min, y_max


def style_axis(
    ax: plt.Axes,
    t: np.ndarray,
    ylabel_tex: str,
    title_tex: str | None = None,
) -> None:
  """Applica tacche, formattazione scientifica dell'asse X, etichette e bordi."""
  lpt.plot_typo.apply_academic_ticks_and_grid(ax, **TICKS_KW)
  ax.set_xlabel(lpt.plot_typo.format_sci_axis(ax, t, r"Tempo", axis="x", unit="s"))
  ax.set_ylabel(ylabel_tex)
  if title_tex:
    ax.set_title(title_tex)
  for spine in ax.spines.values():
    spine.set_linewidth(1.5)


def make_legend(ax: plt.Axes, ncol: int = 1, markerscale: float = 1.0, loc: str = "upper right") -> None:
  """Crea la legenda con cornice squadrata coerente con waveform_ltspice_plot_2.py."""
  leg = ax.legend(
      loc=loc,
      frameon=True,
      fancybox=False,
      facecolor="white",
      edgecolor="black",
      framealpha=1.0,
      borderpad=0.4,
      handlelength=1.4,
      ncol=ncol,
      markerscale=markerscale,
  )
  leg.get_frame().set_linewidth(1.2)


def plot_waveform_with_bounds(
    ax: plt.Axes,
    t: np.ndarray,
    y: np.ndarray,
    label_prefix: str,
    color: str,
    s: float = MARKER_SIZE,
    n_extreme: int = N_EXTREME_POINTS,
) -> None:
  """Scatter di una forma d'onda con V_pp in legenda e rette di max/min su top-n punti."""
  y_min, y_max = robust_extrema(y, n=n_extreme)
  v_pp = abs(y_max - y_min)
  safe_prefix = escape_tex_text(label_prefix)

  ax.scatter(
      t,
      y,
      color=color,
      s=s,
      rasterized=False,
      label=f"{safe_prefix}: " + rf"$V_{{\mathrm{{pp}}}} = {v_pp:.2f}\,\mathrm{{V}}$",
      marker=".",
  )
  ax.axhline(y_max, color=color, linestyle="--", linewidth=HLINE_WIDTH, alpha=0.9)
  ax.axhline(y_min, color=color, linestyle="--", linewidth=HLINE_WIDTH, alpha=0.9)
  print(
      f"{safe_prefix} (top-{n_extreme}): V_pp = {v_pp:.4g} V, "
      f"max = {y_max:.4g} V, min = {y_min:.4g} V"
  )


def plot_combined_residuals_figure(
    t: np.ndarray,
    res_in: np.ndarray,
    res_out: np.ndarray,
    name: str,
    color_in: str = "#1f77b4",
    color_out: str = "#2ca02c",
) -> plt.Figure:
  """Crea un unico scatter dei residui (Exp - Sim) per canali IN e OUT."""
  mean_in, std_in = float(np.mean(res_in)), float(np.std(res_in, ddof=1))
  mean_out, std_out = float(np.mean(res_out)), float(np.std(res_out, ddof=1))

  fig = plt.figure(figsize=FIG_SIZE)
  ax = fig.add_subplot()

  ax.axhline(0.0, color="#444444", linestyle=":", linewidth=HLINE_WIDTH)

  ax.scatter(
      t,
      res_in,
      color=color_in,
      s=MARKER_SIZE,
      alpha=0.75,
      marker="o",
      rasterized=False,
      label=(
          r"IN $\mu = ("
          + f"{mean_in:.1g}"
          + r"\pm"
          + f"{std_in:.1g}"
          + r")\,\mathrm{V}$"
      ),
  )
  ax.axhline(mean_in, color=color_in, linestyle="--", linewidth=HLINE_WIDTH, alpha=0.9)
  ax.axhspan(mean_in - std_in, mean_in + std_in, color=color_in, alpha=0.12)

  ax.scatter(
      t,
      res_out,
      color=color_out,
      s=MARKER_SIZE,
      alpha=0.75,
      marker="o",
      rasterized=False,
      label=(
          r"OUT $\mu = ("
          + f"{mean_out:.1g}"
          + r"\pm"
          + f"{std_out:.1g}"
          + r")\,\mathrm{V}$"
      ),
  )
  ax.axhline(mean_out, color=color_out, linestyle="--", linewidth=HLINE_WIDTH, alpha=0.9)
  ax.axhspan(mean_out - std_out, mean_out + std_out, color=color_out, alpha=0.12)

  style_axis(
      ax,
      t=t,
      ylabel_tex=r"Residui $V_{\mathrm{exp}} - V_{\mathrm{sim}}\ [\mathrm{V}]$",
      title_tex=escape_tex_text(""),
  )
  make_legend(ax, ncol=1, markerscale=2.5)
  fig.tight_layout()

  output_dir.mkdir(parents=True, exist_ok=True)
  fig.savefig(
      output_dir / f"waveforms_synced_residual_plot_in_out_{name}.pdf",
      dpi=300,
      bbox_inches="tight",
  )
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

  # 1. Scatter forme d'onda sovrapposte (etichette pulite senza nomi colonne)
  fig_waves = plt.figure(figsize=FIG_SIZE)
  ax_waves = fig_waves.add_subplot()

  plot_waveform_with_bounds(
      ax_waves, t, y_sim_in,
      label_prefix="Sim IN", color="#1f77b4", s=4, n_extreme=N_EXTREME_POINTS
  )
  plot_waveform_with_bounds(
      ax_waves, t, y_sim_out,
      label_prefix="Sim OUT", color="#ff7f0e", s=4, n_extreme=N_EXTREME_POINTS
  )
  plot_waveform_with_bounds(
      ax_waves, t, y_exp_out,
      label_prefix="Exp OUT", color="#2ca02c", s=4, n_extreme=N_EXTREME_POINTS
  )
  plot_waveform_with_bounds(
      ax_waves, t, y_exp_in,
      label_prefix="Exp IN", color="#d62728", s=4, n_extreme=N_EXTREME_POINTS
  )

  style_axis(
      ax_waves,
      t=t,
      ylabel_tex=r"Tensione $[\mathrm{V}]$",
      title_tex=escape_tex_text(""),
  )
  make_legend(ax_waves, ncol=1, markerscale=3.0)
  fig_waves.tight_layout()

  output_dir.mkdir(parents=True, exist_ok=True)
  fig_waves.savefig(
      output_dir / f"waveforms_synced_{name}.pdf",
      dpi=300,
      bbox_inches="tight",
  )

  # 2. Unico scatter dei residui per ingresso e uscita
  plot_combined_residuals_figure(
      t=t,
      res_in=res_in,
      res_out=res_out,
      name=name,
      color_in="#1f77b4",
      color_out="#2ca02c",
  )


def main() -> None:
  lpt.plot_typo.setup_academic_style(**STYLE_KW)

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