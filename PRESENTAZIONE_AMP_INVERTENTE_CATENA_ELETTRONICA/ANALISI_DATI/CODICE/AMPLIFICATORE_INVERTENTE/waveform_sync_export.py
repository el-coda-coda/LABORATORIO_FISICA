from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import simulazioni_ltspice as slt

# ================= CONFIGURAZIONE =================
default_folder = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
)
# File e canale usato come riferimento temporale e griglia comune (dt = 0.0)
#REF_NAME = "clipping_29V_1000Hz"
REF_NAME = "freq_taglio"
if REF_NAME == "amplificazione_normale":
    waveform_files: dict[str, Path] = {
        "vtc_15_waveform": (
            default_folder
            / "ANALISI_DATI/SIMULAZIONI/sim_amp_inv_vtc/waveforms/vtc_15_waveform.csv"
        ),
        "amplificazione_normale": (
            default_folder
            / "MISURE_UTILI_AMP_INV/invertente_ch1_4_54V_1000Hz_medie/waveforms.csv"
        ),
    }
elif REF_NAME == "clipping_29V_1000Hz":
    waveform_files: dict[str, Path] = {
        "vtc_14_waveform": (
            default_folder
            / "ANALISI_DATI/SIMULAZIONI/sim_amp_inv_vtc/waveforms/vtc_14_waveform.csv"
        ),
        "clipping_29V_1000Hz": (
            default_folder
            / "MISURE_UTILI_AMP_INV/invertente_clipping_ch1_29V_1000Hz_medie/waveforms.csv"
        ),
    }
elif REF_NAME == 'freq_taglio':
    waveform_files: dict[str, Path] = {
      "freq_16_waveform": (
          default_folder
          / "ANALISI_DATI/SIMULAZIONI/sim_amp_inv_freq_0pF/waveforms/freq_16_waveform.csv"
      ),
      "freq_taglio": (
          default_folder
          / "MISURE_UTILI_AMP_INV/ALL0031/waveforms.csv"
      ),
    }


# Impostazioni trigger di sincronizzazione
SYNC_ENABLE = True
SYNC_CHANNEL_REF = "CH1"   # canale di riferimento per il trigger
SYNC_CHANNEL_SYNC = "CH2"  # canale del segnale da sincronizzare
SYNC_SLOPE = "rising"      # "rising" oppure "falling"
SYNC_LEVEL = 0.0           # soglia in V (None per usare la media del segnale)
SYNC_INDEX_REF = 0         # indice attraversamento sul riferimento
SYNC_ANCHOR_SYNC = 1  # "nearest", "last", "first", "center" o indice intero

# Numero di punti estremi da mediare per stimare V_min e V_max (1 = min/max classico)
N_EXTREME_POINTS = 10

# Intervallo temporale da salvare nel CSV finale (in secondi).
# Usa None per non imporre un limite inferiore/superiore oltre alla sovrapposizione comune.
T_SAVE_MIN: float | None = -0.00125
T_SAVE_MAX: float | None = 0.00125

# File di output
OUTPUT_CSV = (
    default_folder
    / f"ANALISI_DATI/SIMULAZIONI/sim_amp_inv_vtc/waveforms_synced/amplificatore_invertente_{REF_NAME}_sim_osc_sync.csv"
)
# ==================================================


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


def get_available_channels(df: pd.DataFrame) -> list[str]:
  """Rileva automaticamente tutti i canali presenti nel DataFrame (es. CH1, CH2)."""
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


def robust_extrema(y: np.ndarray, n: int = N_EXTREME_POINTS) -> tuple[float, float]:
  """Calcola la media degli n punti più bassi e degli n punti più alti."""
  k = max(1, min(int(n), y.size))
  v_min = float(np.mean(np.partition(y, k - 1)[:k]))
  v_max = float(np.mean(np.partition(y, y.size - k)[-k:]))
  return v_min, v_max


def print_channel_stats(
    file_label: str,
    channel_label: str,
    t: np.ndarray,
    y: np.ndarray,
    n_extreme: int = N_EXTREME_POINTS,
) -> None:
  """Stampa tempo e tensione min/max stimati come media dei punti estremi."""
  v_min, v_max = robust_extrema(y, n=n_extreme)
  v_pp = v_max - v_min
  print(
      f"{file_label} ({channel_label}): "
      f"t_min = {np.min(t):.6g} s, t_max = {np.max(t):.6g} s | "
      f"V_min(top{n_extreme}) = {v_min:.6g} V, "
      f"V_max(top{n_extreme}) = {v_max:.6g} V, "
      f"V_pp = {v_pp:.6g} V"
  )


def main() -> None:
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

  synced_entries: list[dict[str, object]] = []

  for name, read_file in waveform_files.items():
    if not read_file.exists():
      raise FileNotFoundError(f"File non trovato: {read_file}")

    df = pd.read_csv(read_file)
    channels = get_available_channels(df)
    if not channels:
      raise ValueError(f"Nessun canale tensione trovato in {read_file}")

    x, y_trig = extract_waveform(df, channel=SYNC_CHANNEL_SYNC)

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

    t_synced = x + dt
    print(f"[SYNC] {name}: dt = {dt:+.6g} s")

    ch_data: dict[str, np.ndarray] = {}
    for ch in channels:
      _, y_ch = extract_waveform(df, channel=ch)
      ch_data[ch] = y_ch
      print_channel_stats(name, ch, t_synced, y_ch, n_extreme=N_EXTREME_POINTS)

    synced_entries.append({
        "name": name,
        "t": t_synced,
        "channels": ch_data,
    })

  # Costruzione della griglia temporale comune (basata sul riferimento)
  ref_entry = next(e for e in synced_entries if e["name"] == REF_NAME)
  t_grid = np.asarray(ref_entry["t"], dtype=float)

  # Limiti della sovrapposizione comune tra tutte le tracce sincronizzate
  t_overlap_min = max(float(np.min(e["t"])) for e in synced_entries)
  t_overlap_max = min(float(np.max(e["t"])) for e in synced_entries)

  t_low = (
      t_overlap_min
      if T_SAVE_MIN is None
      else max(t_overlap_min, float(T_SAVE_MIN))
  )
  t_high = (
      t_overlap_max
      if T_SAVE_MAX is None
      else min(t_overlap_max, float(T_SAVE_MAX))
  )

  if t_low >= t_high:
    raise ValueError(
        f"Intervallo temporale vuoto: [{t_low:.6g}, {t_high:.6g}] s "
        f"(sovrapposizione disponibile: [{t_overlap_min:.6g}, {t_overlap_max:.6g}] s)."
    )

  mask = (t_grid >= t_low) & (t_grid <= t_high)
  t_common = t_grid[mask]

  out_cols: dict[str, np.ndarray] = {"time_s": t_common}
  for entry in synced_entries:
    sname = str(entry["name"])
    t_s = np.asarray(entry["t"], dtype=float)
    ch_dict: dict[str, np.ndarray] = entry["channels"]  # type: ignore[assignment]

    if sname == REF_NAME:
      for ch, y_s in ch_dict.items():
        out_cols[f"{ch}_{sname}_V"] = y_s[mask]
    else:
      # Ordina e rimuove eventuali timestamp duplicati di LTspice prima dell'interpolazione
      order = np.argsort(t_s)
      t_sorted = t_s[order]
      t_unique, unique_idx = np.unique(t_sorted, return_index=True)
      for ch, y_s in ch_dict.items():
        y_unique = y_s[order][unique_idx]
        out_cols[f"{ch}_{sname}_V"] = np.interp(t_common, t_unique, y_unique)

  df_out = pd.DataFrame(out_cols)
  OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
  df_out.to_csv(OUTPUT_CSV, index=False)

  print(
      f"\n[EXPORT] Salvati {len(df_out)} campioni su intervallo "
      f"[{t_common[0]:.6g}, {t_common[-1]:.6g}] s in:\n  {OUTPUT_CSV}"
  )
  print(f"[EXPORT] Colonne: {list(df_out.columns)}")


if __name__ == "__main__":
  main()