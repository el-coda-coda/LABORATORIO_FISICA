from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd

# ================= CONFIGURAZIONE =================
N_EXTREMA_POINTS = 8
R_IN_OHM = 67.243e3
DEFAULT_FREQ_LIN_HZ = 250.0

BASE_DIR = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/MISURE_UTILI_CATENA/STADIO_FINALE_BIASED"
)
OUT_DIR = BASE_DIR / "tabelle_estratte_bias"

FOLDERS_FREQUENZA = [
    BASE_DIR / "stadio_finale_biased_freq_10Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_30Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_100Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_300Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_1000Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_2500Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_5000Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_6500Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_7500Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_8500Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_12000Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_20000Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_40000Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_80000Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_150000Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_300000Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_300000Hz_5Vpp_medie",
    BASE_DIR / "stadio_finale_biased_freq_600000Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_600000Hz_5Vpp_medie",
    BASE_DIR / "stadio_finale_biased_freq_1000000Hz_medie",
    BASE_DIR / "stadio_finale_biased_freq_1000000Hz_5Vpp_medie",
]

FOLDERS_LINEARITA = [
    BASE_DIR / "stadio_finale_biased_T05_2000Hz_medie",
    BASE_DIR / "stadio_finale_biased_T1us_1000Hz_medie",
    BASE_DIR / "stadio_finale_biased_T2us_500Hz_medie",
    BASE_DIR / "stadio_finale_biased_T3us_500Hz_medie",
    BASE_DIR / "stadio_finale_biased_T4us_250Hz_medie",
    BASE_DIR / "stadio_finale_biased_T5us_250Hz_medie",
    BASE_DIR / "stadio_finale_biased_T6us_250Hz_medie",
    BASE_DIR / "stadio_finale_biased_T7us_250Hz_medie",
    BASE_DIR / "stadio_finale_biased_T8us_250Hz_medie",
    BASE_DIR / "stadio_finale_biased_T9us_250Hz_medie",
    BASE_DIR / "stadio_finale_biased_T10us_250Hz_medie",
    BASE_DIR / "stadio_finale_biased_T11us_250Hz_medie",
    BASE_DIR / "stadio_finale_biased_T12us_250Hz_medie",
    BASE_DIR / "stadio_finale_biased_T15us_250Hz_medie",
    BASE_DIR / "stadio_finale_biased_T20us_250Hz_medie",
    BASE_DIR / "stadio_finale_biased_T25us_250Hz_medie",
    BASE_DIR / "stadio_finale_biased_T30us_250Hz_medie",
]

FOLDERS_T4US = [
    BASE_DIR / "stadio_finale_biased_T4us_05Vin_medie",
    BASE_DIR / "stadio_finale_biased_T4us_10Vin_medie",
    BASE_DIR / "stadio_finale_biased_T4us_1Vin_medie",
    BASE_DIR / "stadio_finale_biased_T4us_250Hz_medie",
    BASE_DIR / "stadio_finale_biased_T4us_2Vin_medie",
    BASE_DIR / "stadio_finale_biased_T4us_4Vin_medie",
    BASE_DIR / "stadio_finale_biased_T4us_6Vin_medie",
    BASE_DIR / "stadio_finale_biased_T4us_8Vin_medie",
]
# ==================================================


@dataclass
class TraceStats:
  t: np.ndarray
  v: np.ndarray
  v_min: float
  v_max: float
  v_pp: float
  vdiv: float


def parse_freq_from_name(name: str) -> float | None:
  m = re.search(
      r"_(?P<val>\d+(?:[.,]\d+)?)\s*(?P<unit>[kKmM]?)[Hh][Zz](?:_|$)", name
  )
  if not m:
    return None
  val = float(m.group("val").replace(",", "."))
  unit = m.group("unit").lower()
  mult = 1e3 if unit == "k" else (1e6 if unit == "m" else 1.0)
  return val * mult


def parse_width_us_from_name(name: str) -> float | None:
  m = re.search(
      r"_T(?P<val>\d+(?:[.,]\d+)?)(?:us)?_", name, flags=re.IGNORECASE
  )
  if not m:
    return None
  raw = m.group("val").replace(",", ".")
  val = float(raw)
  if raw.startswith("0") and len(raw) > 1 and "." not in raw:
    val = float(f"0.{raw[1:]}")
  return val


def _parse_tektronix_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
  if not csv_path.exists():
    return np.array([], dtype=float), np.array([], dtype=float)
  df = pd.read_csv(
      csv_path,
      header=None,
      names=["k", "v", "empty", "t", "volt"],
      engine="python",
      on_bad_lines="skip",
  )
  t = pd.to_numeric(df["t"], errors="coerce").to_numpy(dtype=float)
  v = pd.to_numeric(df["volt"], errors="coerce").to_numpy(dtype=float)
  mask = np.isfinite(t) & np.isfinite(v)
  return t[mask], v[mask]


def compute_trace_stats(
    t: np.ndarray, v: np.ndarray, vdiv: float, n_pts: int
) -> TraceStats:
  if v.size == 0:
    return TraceStats(
        t=t, v=v, v_min=np.nan, v_max=np.nan, v_pp=np.nan, vdiv=vdiv
    )
  k = max(1, min(int(n_pts), v.size // 2 if v.size >= 2 else 1))
  v_sorted = np.sort(v)
  v_min = float(np.mean(v_sorted[:k]))
  v_max = float(np.mean(v_sorted[-k:]))
  return TraceStats(
      t=t, v=v, v_min=v_min, v_max=v_max, v_pp=float(v_max - v_min), vdiv=vdiv
  )


def load_folder_stats(
    folder: Path, n_pts: int = N_EXTREMA_POINTS
) -> tuple[dict, TraceStats, TraceStats]:
  meta_path = folder / "metadata.json"
  if not meta_path.exists():
    raise FileNotFoundError(f"metadata.json non trovato in {folder}")

  with meta_path.open(encoding="utf-8") as f:
    meta = json.load(f)

  traces_meta = meta.get("traces", {})
  prefix = str(meta.get("prefix") or folder.name)

  t1 = v1 = np.array([], dtype=float)
  t2 = v2 = np.array([], dtype=float)

  wcsv = folder / "waveforms.csv"
  if wcsv.exists() and wcsv.stat().st_size > 0:
    df_w = pd.read_csv(wcsv)
    t_col = next((c for c in ["time_s", "time", "t"] if c in df_w.columns), None)
    if t_col is not None and "CH1_V" in df_w.columns and "CH2_V" in df_w.columns:
      t_raw = pd.to_numeric(df_w[t_col], errors="coerce").to_numpy(dtype=float)
      v1_raw = pd.to_numeric(df_w["CH1_V"], errors="coerce").to_numpy(
          dtype=float
      )
      v2_raw = pd.to_numeric(df_w["CH2_V"], errors="coerce").to_numpy(
          dtype=float
      )
      m1 = np.isfinite(t_raw) & np.isfinite(v1_raw)
      m2 = np.isfinite(t_raw) & np.isfinite(v2_raw)
      t1, v1 = t_raw[m1], v1_raw[m1]
      t2, v2 = t_raw[m2], v2_raw[m2]

  if t1.size == 0 or v1.size == 0:
    t1, v1 = _parse_tektronix_csv(folder / f"{prefix}CH1.CSV")
  if t2.size == 0 or v2.size == 0:
    t2, v2 = _parse_tektronix_csv(folder / f"{prefix}CH2.CSV")

  for ch_key, t_arr, v_arr in [("CH1", t1, v1), ("CH2", t2, v2)]:
    if t_arr.size != v_arr.size and ch_key in traces_meta:
      tr = traces_meta[ch_key]
      xincr = float(tr.get("xincr", 0.0))
      xzero = float(tr.get("xzero", 0.0))
      if v_arr.size > 0 and xincr > 0:
        t_gen = xzero + np.arange(v_arr.size, dtype=float) * xincr
        if ch_key == "CH1":
          t1 = t_gen
        else:
          t2 = t_gen

  vdiv1 = float(traces_meta.get("CH1", {}).get("vertical_scale", np.nan))
  vdiv2 = float(traces_meta.get("CH2", {}).get("vertical_scale", np.nan))

  st1 = compute_trace_stats(t1, v1, vdiv=vdiv1, n_pts=n_pts)
  st2 = compute_trace_stats(t2, v2, vdiv=vdiv2, n_pts=n_pts)
  return meta, st1, st2


def measure_pulse_width_s(st: TraceStats) -> float:
  """Larghezza impulso a metà tra v_min e v_max (nessuna stima di baseline richiesta)."""
  if (
      st.t.size < 10
      or st.v.size != st.t.size
      or not np.isfinite(st.v_pp)
      or st.v_pp <= 1e-9
  ):
    return float("nan")
  v_mid = 0.5 * (st.v_min + st.v_max)
  above = st.v >= v_mid
  crossings = np.flatnonzero(above[:-1] != above[1:])
  if crossings.size < 2:
    return float("nan")

  t_cross: list[float] = []
  for idx in crossings:
    y0, y1 = float(st.v[idx]), float(st.v[idx + 1])
    t0, t1 = float(st.t[idx]), float(st.t[idx + 1])
    frac = (v_mid - y0) / (y1 - y0) if (y1 - y0) != 0 else 0.0
    t_cross.append(t0 + np.clip(frac, 0.0, 1.0) * (t1 - t0))

  return float(max(t_cross) - min(t_cross))


def process_linearity(
    folders: list[str | Path], n_pts: int = N_EXTREMA_POINTS
) -> pd.DataFrame:
  rows: list[dict[str, object]] = []

  for item in folders:
    folder = Path(item)
    meta, st1, st2 = load_folder_stats(folder, n_pts=n_pts)

    t_s = measure_pulse_width_s(st1)
    t_us = (
        float(t_s * 1e6)
        if np.isfinite(t_s)
        else parse_width_us_from_name(folder.name)
    )
    if t_us is not None and np.isfinite(t_us):
      t_s = float(t_us) * 1e-6

    freq_hz = parse_freq_from_name(folder.name) or DEFAULT_FREQ_LIN_HZ
    qin_pc = (
        float((st1.v_pp / R_IN_OHM) * t_s * 1e12)
        if (np.isfinite(st1.v_pp) and np.isfinite(t_s))
        else float("nan")
    )

    rows.append({
        "cartella": folder.name,
        "Freq_Hz": freq_hz,
        "T_us": t_us,
        "CH1_min_V": st1.v_min,
        "CH1_max_V": st1.v_max,
        "Vin_pp_V": st1.v_pp,
        "Vdiv_in_V": st1.vdiv,
        "CH2_min_V": st2.v_min,
        "CH2_max_V": st2.v_max,
        "Vout_pp_V": st2.v_pp,
        "Vdiv_out_V": st2.vdiv,
        "Qin_pC": qin_pc,
        "timestamp": meta.get("timestamp", ""),
    })

  return pd.DataFrame(rows)


def process_frequency(
    folders: list[str | Path], n_pts: int = N_EXTREMA_POINTS
) -> pd.DataFrame:
  rows: list[dict[str, object]] = []

  for item in folders:
    folder = Path(item)
    meta, st1, st2 = load_folder_stats(folder, n_pts=n_pts)

    f_hz = parse_freq_from_name(folder.name)
    f_khz = float(f_hz / 1e3) if f_hz is not None else float("nan")
    a_db = (
        float(20.0 * np.log10(st2.v_pp / st1.v_pp))
        if (
            np.isfinite(st1.v_pp)
            and st1.v_pp > 0
            and np.isfinite(st2.v_pp)
            and st2.v_pp > 0
        )
        else float("nan")
    )

    rows.append({
        "cartella": folder.name,
        "freq_kHz": f_khz,
        "CH1_min_V": st1.v_min,
        "CH1_max_V": st1.v_max,
        "Vpp_IN_V": st1.v_pp,
        "Vdiv_IN_V": st1.vdiv,
        "CH2_min_V": st2.v_min,
        "CH2_max_V": st2.v_max,
        "Vpp_OUT_V": st2.v_pp,
        "Vdiv_OUT_V": st2.vdiv,
        "A_dB": a_db,
        "timestamp": meta.get("timestamp", ""),
    })

  return pd.DataFrame(rows)


def main() -> None:
  OUT_DIR.mkdir(parents=True, exist_ok=True)

  if FOLDERS_LINEARITA:
    df_lin = process_linearity(FOLDERS_LINEARITA, n_pts=N_EXTREMA_POINTS)
    csv_lin = OUT_DIR / "tabella_linearita_bias.csv"
    df_lin.to_csv(csv_lin, index=False)

    print(
        f"\n=== TABELLA LINEARITÀ (media su {N_EXTREMA_POINTS} estremi) ==="
    )
    print(df_lin.to_string(index=False))
    print("\n# Copia in lin_table = [")
    for r in df_lin.itertuples(index=False):
      print(
          f"    ({r.Freq_Hz:.4g}, {r.T_us:.4g}, {r.Qin_pC:.13f}, "
          f"{r.Vout_pp_V:.6g}, {r.Vdiv_out_V:.6g}),"
      )
    print("]")
    print(f"\nSalvato CSV in: {csv_lin}")

  if FOLDERS_T4US:
    df_t4us = process_linearity(FOLDERS_T4US, n_pts=N_EXTREMA_POINTS)
    csv_t4us = OUT_DIR / "tabella_t4us_bias.csv"
    df_t4us.to_csv(csv_t4us, index=False)

    print(f"\n=== TABELLA T4US (media su {N_EXTREMA_POINTS} estremi) ===")
    print(df_t4us.to_string(index=False))
    print("\n# Copia in lin_table_4tus = [")
    for r in df_t4us.itertuples(index=False):
      print(
          f"    ({r.Freq_Hz:.4g}, {r.T_us:.4g}, {r.Qin_pC:.13f}, "
          f"{r.Vout_pp_V:.6g}, {r.Vdiv_out_V:.6g}),"
      )
    print("]")
    print(f"\nSalvato CSV in: {csv_t4us}")

  if FOLDERS_FREQUENZA:
    df_freq = process_frequency(FOLDERS_FREQUENZA, n_pts=N_EXTREMA_POINTS)
    csv_freq = OUT_DIR / "tabella_frequenza_bias.csv"
    df_freq.to_csv(csv_freq, index=False)

    print(
        f"\n=== TABELLA FREQUENZA (media su {N_EXTREMA_POINTS} estremi) ==="
    )
    print(df_freq.to_string(index=False))
    print("\n# Copia in freq_table = [")
    for r in df_freq.itertuples(index=False):
      print(
          f"    ({r.freq_kHz:.6g}, {r.Vpp_IN_V:.6g}, {r.Vdiv_IN_V:.6g}, "
          f"{r.Vpp_OUT_V:.6g}, {r.Vdiv_OUT_V:.6g}, {r.A_dB:.8f}),"
      )
    print("]")
    print(f"\nSalvato CSV in: {csv_freq}")


if __name__ == "__main__":
  main()