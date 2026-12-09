from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd

# ================= CONFIGURAZIONE =================
N_EXTREMA_POINTS = 5
SHOW_DIAGNOSTICS = True

BASE_DIR = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/MISURE_UTILI_CATENA"
)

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

R_IN_OHM = 67.243e3
DEFAULT_FREQ_LIN_HZ = 250.0
OUT_DIR = BASE_DIR / "tabelle_estratte_bias"
# ==================================================


@dataclass
class TraceData:
  t: np.ndarray
  v: np.ndarray
  vdiv: float
  vpp_meta: float | None
  trigger_idx: int | None


def parse_freq_from_name(name: str) -> float | None:
  """Estrae la frequenza in Hz dal nome della cartella (es. '_6500Hz_' o '_250Hz_')."""
  m = re.search(
      r"_(?P<val>\d+(?:[.,]\d+)?)\s*(?P<unit>[kKmM]?)[Hh][Zz](?:_|$)", name
  )
  if not m:
    return None
  val = float(m.group("val").replace(",", "."))
  unit = m.group("unit").lower()
  mult = 1e3 if unit == "k" else (1e6 if unit == "m" else 1.0)
  return val * mult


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


def load_folder_traces(folder: Path) -> tuple[dict, TraceData, TraceData]:
  meta_path = folder / "metadata.json"
  if not meta_path.exists():
    raise FileNotFoundError(f"metadata.json non trovato in {folder}")

  with meta_path.open(encoding="utf-8") as f:
    meta = json.load(f)

  traces_meta = meta.get("traces", {})
  prefix = str(meta.get("prefix") or folder.name)

  pk2pk_meta: dict[str, float] = {}
  for m in meta.get("measurements", []):
    if str(m.get("type", "")).upper() == "PK2PK" and "source" in m:
      try:
        pk2pk_meta[str(m["source"]).upper()] = float(m["value"])
      except (TypeError, ValueError):
        pass

  wcsv = folder / "waveforms.csv"
  loaded_from_wcsv = False
  t1 = v1 = np.array([], dtype=float)
  t2 = v2 = np.array([], dtype=float)

  if wcsv.exists() and wcsv.stat().st_size > 0:
    df_w = pd.read_csv(wcsv)
    t_col = next((c for c in ["time_s", "time", "t"] if c in df_w.columns), None)
    if t_col is not None and "CH1_V" in df_w.columns and "CH2_V" in df_w.columns:
      t1 = pd.to_numeric(df_w[t_col], errors="coerce").to_numpy(dtype=float)
      v1 = pd.to_numeric(df_w["CH1_V"], errors="coerce").to_numpy(dtype=float)
      m1 = np.isfinite(t1) & np.isfinite(v1)
      t1, v1 = t1[m1], v1[m1]

      t2 = pd.to_numeric(df_w[t_col], errors="coerce").to_numpy(dtype=float)
      v2 = pd.to_numeric(df_w["CH2_V"], errors="coerce").to_numpy(dtype=float)
      m2 = np.isfinite(t2) & np.isfinite(v2)
      t2, v2 = t2[m2], v2[m2]
      loaded_from_wcsv = t1.size > 0 and t2.size > 0

  if not loaded_from_wcsv:
    t1, v1 = _parse_tektronix_csv(folder / f"{prefix}CH1.CSV")
    t2, v2 = _parse_tektronix_csv(folder / f"{prefix}CH2.CSV")

  for ch_key, t_arr in [("CH1", t1), ("CH2", t2)]:
    if t_arr.size == 0 and ch_key in traces_meta:
      tr = traces_meta[ch_key]
      n_pts = int(tr.get("record_length", 0))
      xincr = float(tr.get("xincr", 0.0))
      xzero = float(tr.get("xzero", 0.0))
      if n_pts > 0 and xincr > 0:
        t_gen = xzero + np.arange(n_pts, dtype=float) * xincr
        if ch_key == "CH1":
          t1 = t_gen
        else:
          t2 = t_gen

  ch1_meta = traces_meta.get("CH1", {})
  ch2_meta = traces_meta.get("CH2", {})
  vdiv1 = float(ch1_meta.get("vertical_scale", np.nan))
  vdiv2 = float(ch2_meta.get("vertical_scale", np.nan))
  trig1 = int(ch1_meta["trigger_point"]) if "trigger_point" in ch1_meta else None
  trig2 = int(ch2_meta["trigger_point"]) if "trigger_point" in ch2_meta else None

  tr1 = TraceData(
      t=t1, v=v1, vdiv=vdiv1, vpp_meta=pk2pk_meta.get("CH1"), trigger_idx=trig1
  )
  tr2 = TraceData(
      t=t2, v=v2, vdiv=vdiv2, vpp_meta=pk2pk_meta.get("CH2"), trigger_idx=trig2
  )
  return meta, tr1, tr2


def robust_min_max(
    v: np.ndarray, n_pts: int = N_EXTREMA_POINTS
) -> tuple[float, float]:
  """Media degli n_pts valori più bassi e degli n_pts valori più alti."""
  if v.size == 0:
    return float("nan"), float("nan")
  k = max(1, min(int(n_pts), v.size // 2 if v.size >= 2 else 1))
  v_sorted = np.sort(v)
  return float(np.mean(v_sorted[:k])), float(np.mean(v_sorted[-k:]))


def estimate_pretrigger_baseline(tr: TraceData) -> float:
  """Stima la baseline usando la regione pre-trigger (utile per CH1 e durata impulso)."""
  if tr.v.size == 0:
    return float("nan")
  if tr.trigger_idx is not None and tr.trigger_idx > 25:
    end_pre = min(tr.v.size, tr.trigger_idx - 15)
    if end_pre >= 10:
      return float(np.median(tr.v[:end_pre]))
  if tr.t.size == tr.v.size:
    pre_t = tr.v[tr.t < -1e-7]
    if pre_t.size >= 10:
      return float(np.median(pre_t))
  n_head = max(10, tr.v.size // 20)
  return float(np.median(tr.v[:n_head]))


def get_vpp(tr: TraceData, n_pts: int = N_EXTREMA_POINTS) -> float:
  """Differenza tra media degli n_pts massimi e media degli n_pts minimi."""
  if tr.v.size >= 2:
    v_min, v_max = robust_min_max(tr.v, n_pts=n_pts)
    return float(v_max - v_min)
  if tr.vpp_meta is not None and np.isfinite(tr.vpp_meta):
    return float(tr.vpp_meta)
  return float("nan")


def get_peak_excursion(tr: TraceData, n_pts: int = N_EXTREMA_POINTS) -> float:
  """Escursione di picco rispetto alla baseline pre-trigger mediando sugli n_pts estremi."""
  if tr.v.size >= 10:
    v_base = estimate_pretrigger_baseline(tr)
    v_min, v_max = robust_min_max(tr.v, n_pts=n_pts)
    return float(max(abs(v_max - v_base), abs(v_base - v_min)))
  return get_vpp(tr, n_pts=n_pts)


def estimate_pulse_width_s(
    tr: TraceData, n_pts: int = N_EXTREMA_POINTS
) -> float:
  """Stima la durata T [s] dell'impulso a mezza altezza rispetto alla baseline pre-trigger."""
  t, v = tr.t, tr.v
  if t.size < 10 or v.size != t.size or np.ptp(t) <= 0:
    return float("nan")
  v_base = estimate_pretrigger_baseline(tr)
  v_min, v_max = robust_min_max(v, n_pts=n_pts)

  amp_signed = (
      (v_max - v_base)
      if abs(v_max - v_base) >= abs(v_base - v_min)
      else (v_min - v_base)
  )
  if abs(amp_signed) < 1e-9:
    return float("nan")

  norm = (v - v_base) / amp_signed
  above = norm >= 0.5
  crossings = np.flatnonzero(above[:-1] != above[1:])
  if crossings.size < 2:
    return float("nan")

  t_cross: list[float] = []
  for idx in crossings:
    y0, y1 = float(norm[idx]), float(norm[idx + 1])
    t0, t1 = float(t[idx]), float(t[idx + 1])
    frac = (0.5 - y0) / (y1 - y0) if (y1 - y0) != 0 else 0.0
    t_cross.append(t0 + np.clip(frac, 0.0, 1.0) * (t1 - t0))

  return float(max(t_cross) - min(t_cross))


def estimate_freq_hz(t: np.ndarray, v: np.ndarray) -> float:
  """Stima la frequenza [Hz] di una sinusoide tramite FFT o attraversamenti dello zero."""
  if t.size < 20 or v.size != t.size:
    return float("nan")
  dt_arr = np.diff(t)
  dt = float(np.median(dt_arr))
  if dt <= 0:
    return float("nan")

  v_centered = v - float(np.mean(v))
  if np.std(v_centered) < 1e-12:
    return float("nan")

  up_idx = np.flatnonzero((v_centered[:-1] < 0.0) & (v_centered[1:] >= 0.0))
  if up_idx.size >= 3:
    t_cross = [
        float(t[i])
        + (
            -float(v_centered[i])
            / (float(v_centered[i + 1]) - float(v_centered[i]))
        )
        * (float(t[i + 1]) - float(t[i]))
        for i in up_idx
        if (v_centered[i + 1] - v_centered[i]) != 0
    ]
    periods = np.diff(np.asarray(t_cross, dtype=float))
    valid_p = periods[periods > 0]
    if valid_p.size >= 2:
      return float(1.0 / np.median(valid_p))

  if np.max(np.abs(dt_arr - dt)) <= 1e-3 * dt:
    window = np.hanning(v_centered.size)
    spec = np.abs(np.fft.rfft(v_centered * window))
    freqs = np.fft.rfftfreq(v_centered.size, d=dt)
    if freqs.size > 1:
      k_peak = int(np.argmax(spec[1:])) + 1
      return float(freqs[k_peak])

  return float("nan")


def process_linearity_folders(
    folders: list[str | Path], n_pts: int = N_EXTREMA_POINTS
) -> pd.DataFrame:
  rows: list[dict[str, object]] = []

  for item in folders:
    folder = Path(item)
    meta, tr1, tr2 = load_folder_traces(folder)

    t_s = estimate_pulse_width_s(tr1, n_pts=n_pts)
    t_us = float(t_s * 1e6) if np.isfinite(t_s) else float("nan")

    v_pulse_in = get_peak_excursion(tr1, n_pts=n_pts)
    if not np.isfinite(v_pulse_in) or v_pulse_in <= 0:
      v_pulse_in = get_vpp(tr1, n_pts=n_pts)

    qin_pc = (
        float((v_pulse_in / R_IN_OHM) * t_s * 1e12)
        if (np.isfinite(v_pulse_in) and np.isfinite(t_s))
        else float("nan")
    )

    # Per CH2, l'impulso è unipolare sopra la baseline di riposo: usiamo media dei n_pts massimi meno media dei n_pts minimi
    v_min_2, v_max_2 = robust_min_max(tr2.v, n_pts=n_pts)
    vout_v = (
        float(v_max_2 - v_min_2)
        if (np.isfinite(v_min_2) and np.isfinite(v_max_2))
        else get_vpp(tr2, n_pts=n_pts)
    )

    ch2_meta = meta.get("traces", {}).get("CH2", {})
    v_pos_div = float(ch2_meta.get("vertical_position_div", 0.0))
    v_top_screen = (4.0 - v_pos_div) * tr2.vdiv

    if SHOW_DIAGNOSTICS:
      print(
          f"[DIAG] {folder.name:38s} | min2={v_min_2:+.3f} V | "
          f"max2={v_max_2:+.3f} V | dV={vout_v:.3f} V | top_osc={v_top_screen:+.3f} V"
      )

    freq_hz = parse_freq_from_name(folder.name)
    if freq_hz is None:
      freq_hz = DEFAULT_FREQ_LIN_HZ

    rows.append({
        "cartella": folder.name,
        "Freq_Hz": freq_hz,
        "T_us": t_us,
        "Vin_pulse_V": v_pulse_in,
        "Qin_pC": qin_pc,
        "Vout_V": vout_v,
        "V_min_2_V": v_min_2,
        "V_max_2_V": v_max_2,
        "V_top_osc_V": v_top_screen,
        "Vdiv_out_V": tr2.vdiv,
        "Vdiv_in_V": tr1.vdiv,
        "n_pts_media": n_pts,
        "timestamp": meta.get("timestamp", ""),
    })

  return pd.DataFrame(rows)


def process_frequency_folders(
    folders: list[str | Path], n_pts: int = N_EXTREMA_POINTS
) -> pd.DataFrame:
  rows: list[dict[str, object]] = []

  for item in folders:
    folder = Path(item)
    meta, tr1, tr2 = load_folder_traces(folder)

    f_hz = parse_freq_from_name(folder.name)
    if f_hz is None:
      f_hz = estimate_freq_hz(tr1.t, tr1.v)
      if not np.isfinite(f_hz):
        f_hz = estimate_freq_hz(tr2.t, tr2.v)
    f_khz = (
        float(f_hz / 1e3)
        if (f_hz is not None and np.isfinite(f_hz))
        else float("nan")
    )

    vpp_in = get_vpp(tr1, n_pts=n_pts)
    vpp_out = get_vpp(tr2, n_pts=n_pts)
    a_db = (
        float(20.0 * np.log10(vpp_out / vpp_in))
        if (
            np.isfinite(vpp_in)
            and vpp_in > 0
            and np.isfinite(vpp_out)
            and vpp_out > 0
        )
        else float("nan")
    )

    rows.append({
        "cartella": folder.name,
        "freq_kHz": f_khz,
        "Vpp_IN_V": vpp_in,
        "Vdiv_IN_V": tr1.vdiv,
        "Vpp_OUT_V": vpp_out,
        "Vdiv_OUT_V": tr2.vdiv,
        "A_dB": a_db,
        "n_pts_media": n_pts,
        "timestamp": meta.get("timestamp", ""),
    })

  return pd.DataFrame(rows)


def main() -> None:
  OUT_DIR.mkdir(parents=True, exist_ok=True)

  if FOLDERS_LINEARITA:
    df_lin = process_linearity_folders(FOLDERS_LINEARITA, n_pts=N_EXTREMA_POINTS)
    csv_lin = OUT_DIR / "tabella_linearita_bias.csv"
    df_lin.to_csv(csv_lin, index=False)

    print(
        f"\n=== TABELLA LINEARITÀ (BIAS, media su {N_EXTREMA_POINTS} punti) ==="
    )
    print(df_lin.to_string(index=False))
    print("\n# Copia in lin_table = [")
    for r in df_lin.itertuples(index=False):
      print(
          f"    ({r.Freq_Hz:.4g}, {r.T_us:.4g}, {r.Qin_pC:.13f}, "
          f"{r.Vout_V:.6g}, {r.Vdiv_out_V:.6g}),"
      )
    print("]")
    print(f"\nSalvato CSV in: {csv_lin}")

  if FOLDERS_FREQUENZA:
    df_freq = process_frequency_folders(
        FOLDERS_FREQUENZA, n_pts=N_EXTREMA_POINTS
    )
    csv_freq = OUT_DIR / "tabella_frequenza_bias.csv"
    df_freq.to_csv(csv_freq, index=False)

    print(
        f"\n=== TABELLA FREQUENZA (BIAS, media su {N_EXTREMA_POINTS} punti) ==="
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