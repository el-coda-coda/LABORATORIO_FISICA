from pathlib import Path
import LabPhysicsTools as lpt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import simulazioni_ltspice as slt

default_folder = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
)

waveform_files: dict[str, Path] = {
    "sim": (
        default_folder
        / "ANALISI_DATI/SIMULAZIONI/sim_amp_inv_vtc/waveforms/vtc_15_waveform.csv"
    ),
    "exp": (
        default_folder
        / "MISURE_UTILI_AMP_INV/invertente_ch1_4_54V_1000Hz_medie/waveforms.csv"
    ),
}

# Impostazioni trigger di sincronizzazione rispetto a REF_NAME
REF_NAME = "exp"
SYNC_ENABLE = True
SYNC_CHANNEL_REF = "CH2"   # canale di riferimento per il trigger
SYNC_CHANNEL_SYNC = "CH1"  # canale del segnale da sincronizzare
SYNC_SLOPE = "rising"      # "rising" oppure "falling"
SYNC_LEVEL = 0.0           # soglia in V (None per usare la media del segnale)
SYNC_INDEX_REF = 0         # indice attraversamento sul riferimento
SYNC_ANCHOR_SYNC = 1  # "last", "first", "center", "nearest" o indice intero

plt.rcParams["axes.linewidth"] = 1.5

def cm_to_in(height: float, width: float, conv = 1/2.54):
    return height * conv, width * conv

HEIGHT, WIDTH = 14, 10 #cm_to_in(5, 7)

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
      f"{ch_upper}_V",
      f"V_{ch_upper}_V",
      f"V({ch_upper})",
      ch_upper,
      f"{ch_upper.lower()}_V",
      f"V_{ch_upper.lower()}_V",
      f"V({ch_upper.lower()})",
      ch_upper.lower(),
  ]
  volt_col = next((c for c in volt_candidates if c in df.columns), None)
  if volt_col is None:
    raise KeyError(
        f"Colonna per '{channel}' non trovata. Colonne disponibili:"
        f" {list(df.columns)}"
    )

  return df[time_col].to_numpy(dtype=float), df[volt_col].to_numpy(dtype=float)


def escape_tex_text(text: str) -> str:
  """Protegge i caratteri speciali di base per il rendering LaTeX."""
  return text.replace("\\", r"\textbackslash{}").replace("_", r"\_")


def plot_channel(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    label_prefix: str,
    color: str,
    linestyle: str = "-",
) -> None:
  """Traccia una forma d'onda e le relative rette orizzontali di max e min."""
  y_max = float(np.max(y))
  y_min = float(np.min(y))
  v_pp = abs(y_max - y_min)
  safe_prefix = escape_tex_text(label_prefix)

  (line,) = ax.plot(
      x,
      y,
      color=color,
      linestyle=linestyle,
      lw=1.4,
      label=(
          f"{safe_prefix}: "
          + rf"$V_{{\mathrm{{pp}}}} = {v_pp:.2f}\,\mathrm{{V}}$"
      ),
  )
  line_color = line.get_color()

  ax.axhline(
      y_max, color=line_color, linestyle="--", linewidth=1.0, alpha=0.85
  )
  ax.axhline(
      y_min, color=line_color, linestyle="--", linewidth=1.0, alpha=0.85
  )


def print_channel_stats(
    file_label: str, channel_label: str, t: np.ndarray, y: np.ndarray
) -> tuple[float, float, float, float]:
  """Stampa sul terminale tempo e tensione minimi e massimi per un canale."""
  t_min = float(np.min(t))
  t_max = float(np.max(t))
  y_min = float(np.min(y))
  y_max = float(np.max(y))
  print(
      f"{file_label} ({channel_label}): "
      f"t_min = {t_min:.6g} s, t_max = {t_max:.6g} s | "
      f"V_min = {y_min:.6g} V, V_max = {y_max:.6g} V"
  )
  return t_min, t_max, y_min, y_max

if REF_NAME not in waveform_files:
  raise KeyError(
      f"Riferimento '{REF_NAME}' non trovato in waveform_files:"
      f" {list(waveform_files.keys())}"
  )

ref_path = waveform_files[REF_NAME]
if not ref_path.exists():
  raise FileNotFoundError(f"File di riferimento non trovato: {ref_path}")

ref_df = pd.read_csv(ref_path)
ref_t, ref_y = extract_waveform(ref_df, channel=SYNC_CHANNEL_REF)

lpt.plot_typo.setup_academic_style(
    textsize=24.0,
    labelsize=24,
    ticksize=20,
    legendsize=20
)
fig = plt.figure(figsize=(HEIGHT, WIDTH))
ax = fig.add_subplot()

prop_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
fallback_colors = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#8c564b",
]
colors = prop_cycle if prop_cycle else fallback_colors

color_idx = 0
for name, read_file in waveform_files.items():
  if not read_file.exists():
    raise FileNotFoundError(f"File non trovato: {read_file}")

  df = pd.read_csv(read_file)
  x, y_ch1 = extract_waveform(df, channel="CH1")
  _, y_ch2 = extract_waveform(df, channel="CH2")
  _, y_trig = extract_waveform(df, channel=SYNC_CHANNEL_SYNC)

  if name == REF_NAME:
    dt = 0.0
  elif SYNC_ENABLE:
    dt = slt.compute_trigger_dt(
        t_ref=ref_t,
        y_ref=ref_y,
        t_sync=x,
        y_sync=y_trig,
        slope=SYNC_SLOPE,
        level_ref=SYNC_LEVEL,
        level_sync=SYNC_LEVEL,
        index_ref=SYNC_INDEX_REF,
        anchor_sync=SYNC_ANCHOR_SYNC,
    )
  else:
    dt = -float(np.min(x))

  print(
      f"[SYNC] {name}: dt = {dt:+.6g} s "
      f"(ref={REF_NAME}:{SYNC_CHANNEL_REF} -> {SYNC_CHANNEL_SYNC}, "
      f"slope={SYNC_SLOPE}, anchor={SYNC_ANCHOR_SYNC})"
  )

  color_ch1 = colors[color_idx % len(colors)]
  color_idx += 1

  color_ch2 = colors[color_idx % len(colors)]
  color_idx += 1

  plot_channel(
      ax,
      x + dt,
      y_ch1,
      label_prefix=f"CH1 ({name})",
      color=color_ch1,
      linestyle="-",
  )
  print_channel_stats(name, "CH1", x, y_ch1)

  plot_channel(
      ax,
      x + dt,
      y_ch2,
      label_prefix=f"CH2 ({name})",
      color=color_ch2,
      linestyle="-",
  )
  print_channel_stats(name, "CH2", x, y_ch2)
  
  
ax.set_xlim(-0.00125, 0.00125)

ax.set_xlabel(lpt.plot_typo.format_sci_axis(ax, x, r"Time", axis="x", unit="s"))
ax.set_ylabel(r"Voltage $[\mathrm{V}]$")
lpt.plot_typo.apply_academic_ticks_and_grid(ax, major_len=12, minor_len=6, major_width=1.8, minor_width=1.5)
lpt.plot_typo.format_sci_axis(ax, x, r"Time", axis="x", unit="s")
ax.legend(
    loc="upper right",          # "upper left", "lower left", "lower right", "best", ecc.
    frameon=True,
    fancybox=False,             # angoli retti (non arrotondati)
    facecolor="white",
    edgecolor="black",
    framealpha=1.0,
    borderpad=0.4,              # margine interno del riquadro
    handlelength=1.4,           # lunghezza dei tratti/simboli in legenda
    ncol=1,                     # numero di colonne (utile per legende compatte)
)
fig.tight_layout()
fig.savefig(
    default_folder
    / f"PRESENTAZIONE/IMMAGINI/waveform_ltspice_plot_{name}.pdf",
    dpi=300,
    bbox_inches="tight",
)
plt.show()