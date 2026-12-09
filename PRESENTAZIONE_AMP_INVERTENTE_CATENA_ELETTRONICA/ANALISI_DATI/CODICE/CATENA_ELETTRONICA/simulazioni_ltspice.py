from __future__ import annotations
import numpy as np
from pathlib import Path
import re
import subprocess
import ltspice
import pandas as pd

LTSPICE_EXE = "/home/andrea/.wine/drive_c/Program Files/ADI/LTspice/LTspice.exe"
sim_name = "amplificatore_invertente"
circuit_name = "amplificatore_invertente"

def set_all_voltage_sources(
    asc_text: str,
    sources: dict[str, str | float],
) -> str:
  """Aggiorna i valori di sorgenti arbitrarie (es. VG, V+, V-, Vref) nello schema .asc."""
  values = {k: str(v).strip() for k, v in sources.items()}
  lines = asc_text.splitlines()
  out: list[str] = []
  current_inst: str | None = None

  for line in lines:
    m_inst = re.match(r"^SYMATTR\s+InstName\s+(\S+)\s*$", line)
    if m_inst:
      current_inst = m_inst.group(1)
      out.append(line)
      continue

    if current_inst in values and re.match(r"^SYMATTR\s+Value\b", line):
      out.append(f"SYMATTR Value {values[current_inst]}")
      current_inst = None
      continue

    if line.startswith("SYMBOL "):
      current_inst = None

    out.append(line)

  return "\n".join(out) + "\n"


def set_param_directives(asc_text: str, params: dict[str, float]) -> str:
  """Aggiorna o inserisce le direttive `.param` nello schema .asc."""
  text = asc_text
  missing: list[str] = []

  for name, val in params.items():
    pattern = re.compile(
        rf"^(\s*TEXT\s+[^\r\n]*!\.param\s+{re.escape(name)}\s*=).*$",
        flags=re.MULTILINE | re.IGNORECASE,
    )
    if pattern.search(text):
      text = pattern.sub(rf"\g<1>{val:.6e}", text, count=1)
    else:
      missing.append(f"TEXT -336 160 Left 2 !.param {name}={val:.6e}")

  if missing:
    text = text.rstrip() + "\n" + "\n".join(missing) + "\n"
  return text

def find_trigger_crossings(
    t: np.ndarray,
    y: np.ndarray,
    slope: str = "rising",
    level: float | None = None,
) -> np.ndarray:
  """Trova gli istanti interpolati in cui y attraversa `level` con pendenza `slope`."""
  t = np.asarray(t, dtype=float)
  y = np.asarray(y, dtype=float)
  if t.ndim != 1 or y.ndim != 1 or len(t) != len(y) or len(t) < 2:
    raise ValueError(
        "`t` e `y` devono essere array 1D della stessa lunghezza (>= 2)."
    )

  slope_norm = slope.strip().lower()
  if slope_norm not in {"rising", "falling"}:
    raise ValueError("`slope` deve essere 'rising' oppure 'falling'.")

  thr = float(np.mean(y)) if level is None else float(level)
  y0 = y[:-1] - thr
  y1 = y[1:] - thr

  if slope_norm == "rising":
    mask = (y0 <= 0.0) & (y1 > 0.0)
  else:
    mask = (y0 >= 0.0) & (y1 < 0.0)

  idx = np.flatnonzero(mask)
  if len(idx) == 0:
    return np.array([], dtype=float)

  frac = (thr - y[idx]) / (y[idx + 1] - y[idx])
  return t[idx] + frac * (t[idx + 1] - t[idx])

def compute_trigger_dt(
    t_ref: np.ndarray,
    y_ref: np.ndarray,
    t_sync: np.ndarray,
    y_sync: np.ndarray,
    slope: str = "rising",
    level_ref: float | None = 0.0,
    level_sync: float | None = 0.0,
    index_ref: int = 0,
    anchor_sync: str | int = "nearest",
) -> float:
  """Restituisce `dt` da aggiungere a `t_sync` (`t_sync + dt`) per allineare i trigger."""
  tc_ref = find_trigger_crossings(t_ref, y_ref, slope=slope, level=level_ref)
  tc_sync = find_trigger_crossings(t_sync, y_sync, slope=slope, level=level_sync)

  if len(tc_ref) == 0:
    raise RuntimeError(
        f"Nessun fronte '{slope}' trovato sul riferimento (level={level_ref})."
    )
  if len(tc_sync) == 0:
    raise RuntimeError(
        "Nessun fronte"
        f" '{slope}' trovato sul segnale da sincronizzare (level={level_sync})."
    )

  t_tr_ref = float(tc_ref[index_ref])

  if isinstance(anchor_sync, int) and not isinstance(anchor_sync, bool):
    t_tr_sync = float(tc_sync[anchor_sync])
  elif anchor_sync == "first":
    t_tr_sync = float(tc_sync[0])
  elif anchor_sync == "last":
    t_tr_sync = float(tc_sync[-1])
  elif anchor_sync == "center":
    t_mid = 0.5 * (float(np.min(t_sync)) + float(np.max(t_sync)))
    t_tr_sync = float(tc_sync[np.argmin(np.abs(tc_sync - t_mid))])
  elif anchor_sync == "nearest":
    t_tr_sync = float(tc_sync[np.argmin(np.abs(tc_sync - t_tr_ref))])
  else:
    raise ValueError(
        "`anchor_sync` deve essere 'nearest', 'last', 'first', 'center' o un"
        " indice intero."
    )

  return t_tr_ref - t_tr_sync

def load_and_clean_asc(asc_path: Path) -> str:
  """Legge un file .asc in modo robusto e normalizza i prefissi/caratteri SPICE."""
  raw = asc_path.read_bytes()
  text = None
  for enc in ("utf-8-sig", "cp1252", "latin-1"):
    try:
      text = raw.decode(enc)
      break
    except UnicodeDecodeError:
      continue
  if text is None:
    text = raw.decode("latin-1", errors="replace")

  text = text.replace("\u00b5", "u").replace("\u03bc", "u")
  text = re.sub(r"(\b0\.1)[^\w\s\r\n]+", r"\1u", text)
  text = "".join(ch if ord(ch) < 128 else "u" for ch in text)
  return text


def set_voltage_sources(
    asc_text: str,
    vg: str | float,
    v_pos: float | str,
    v_neg: float | str,
) -> str:
  """Aggiorna i valori di VG, V+ e V- in un testo di schema .asc."""
  values = {
      "VG": str(vg).strip(),
      "V+": str(v_pos).strip(),
      "V-": str(v_neg).strip(),
  }

  lines = asc_text.splitlines()
  out: list[str] = []
  current_inst: str | None = None

  for line in lines:
    m_inst = re.match(r"^SYMATTR\s+InstName\s+(\S+)\s*$", line)
    if m_inst:
      current_inst = m_inst.group(1)
      out.append(line)
      continue

    if current_inst in values and re.match(r"^SYMATTR\s+Value\b", line):
      out.append(f"SYMATTR Value {values[current_inst]}")
      current_inst = None
      continue

    if line.startswith("SYMBOL "):
      current_inst = None

    out.append(line)

  return "\n".join(out) + "\n"


def run_ltspice_batch(asc_file: Path, work_dir: Path) -> None:
  """Esegue LTspice.exe in modalità batch su un file .asc tramite Wine."""
  win_path = subprocess.check_output(
      ["winepath", "-w", str(asc_file.resolve())],
      text=True,
  ).strip()

  proc = subprocess.run(
      ["wine", LTSPICE_EXE, "-b", win_path],
      cwd=work_dir,
      capture_output=True,
      text=True,
  )

  log_file = asc_file.with_suffix(".log")
  if proc.returncode != 0:
    print(
        f"[ERRORE] LTspice è uscito con codice {proc.returncode} su"
        f" {asc_file.name}"
    )
    if proc.stdout.strip():
      print("STDOUT:", proc.stdout.strip())
    if proc.stderr.strip():
      print("STDERR:", proc.stderr.strip())
    if log_file.exists():
      print("--- CONTENUTO LOG ---")
      print(log_file.read_text(encoding="utf-8", errors="replace"))
    raise RuntimeError(f"Simulazione fallita per {asc_file.name}")


def parse_meas_log(log_path: Path) -> dict[str, float]:
  """Estrae i valori numerici calcolati dalle direttive .meas nel file .log."""
  results: dict[str, float] = {}
  if not log_path.exists():
    return results

  for line in log_path.read_text(
      encoding="utf-8", errors="replace"
  ).splitlines():
    m = re.match(
        r"^\s*([a-zA-Z0-9_]+)\s*:.*?=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
        line,
    )
    if m:
      results[m.group(1)] = float(m.group(2))
  return results


def export_raw_to_csv(raw_path: Path, csv_path: Path) -> pd.DataFrame:
  """Legge il file .raw di LTspice ed esporta time_s, CH1_V e CH2_V in CSV."""
  l = ltspice.Ltspice(str(raw_path))
  l.parse()

  t = l.get_time()
  var_map = {v.upper(): v for v in l.variables}
  ch1_name = var_map.get("V(CH1)", "V(ch1)")
  ch2_name = var_map.get("V(CH2)", "V(ch2)")

  v_ch1 = l.get_data(ch1_name)
  v_ch2 = l.get_data(ch2_name)

  df_wave = pd.DataFrame({
      "time_s": t,
      "CH1_V": v_ch1,
      "CH2_V": v_ch2,
  })
  df_wave.to_csv(csv_path, index=False)
  return df_wave


def cleanup_run_files(prefix_path: Path, keep_log: bool = False) -> None:
  """Elimina i file temporanei generati da LTspice per un singolo run."""
  exts = [".asc", ".net", ".raw"]
  if not keep_log:
    exts.append(".log")
  for ext in exts:
    p = prefix_path.with_suffix(ext)
    p.unlink(missing_ok=True)


def main() -> None:
  script_dir = Path(__file__).resolve().parent
  base_asc_path = (
      script_dir.parent / "SIMULAZIONI" / f"{circuit_name}.asc"
  )
  if not base_asc_path.exists():
    raise FileNotFoundError(f"File .asc non trovato: {base_asc_path}")

  base_asc = load_and_clean_asc(base_asc_path)

  work_dir = script_dir / "sim_batch"
  out_dir = script_dir.parent / "SIMULAZIONI"
  wave_dir = out_dir / "waveforms"

  work_dir.mkdir(exist_ok=True)
  wave_dir.mkdir(parents=True, exist_ok=True)

  # Lista di casi: (nome, vg_expr, v_pos, v_neg, freq_hz)
  casi = [
      ("lin_1k", "SINE(0 0.51 1k)", 14.94, -14.938, 1000.0),
      ("clip_1k", "SINE(0 3.68 1k)", 14.94, -14.938, 1000.0),
      ("lin_100k", "SINE(0 0.51 100k)", 14.94, -14.938, 100000.0),
  ]

  keep_logs = False
  records: list[dict[str, object]] = []

  for nome, vg_expr, v_pos, v_neg, freq in casi:
    periodo = 1.0 / freq
    t_stop = 5.0 * periodo
    t_from = 3.0 * periodo
    dt_max = periodo / 500.0

    asc_mod = set_voltage_sources(
        base_asc, vg=vg_expr, v_pos=v_pos, v_neg=v_neg
    )

    directives = f"""
TEXT -336 220 Left 2 !.options plotwinsize=0
TEXT -336 250 Left 2 !.save V(CH1) V(CH2)
TEXT -336 280 Left 2 !.tran 0 {t_stop:.6e} 0 {dt_max:.6e}
TEXT -336 310 Left 2 !.meas TRAN v1_max MAX V(CH1) FROM {t_from:.6e} TO {t_stop:.6e}
TEXT -336 340 Left 2 !.meas TRAN v1_min MIN V(CH1) FROM {t_from:.6e} TO {t_stop:.6e}
TEXT -336 370 Left 2 !.meas TRAN v1_pp PARAM v1_max-v1_min
TEXT -336 400 Left 2 !.meas TRAN v2_max MAX V(CH2) FROM {t_from:.6e} TO {t_stop:.6e}
TEXT -336 430 Left 2 !.meas TRAN v2_min MIN V(CH2) FROM {t_from:.6e} TO {t_stop:.6e}
TEXT -336 460 Left 2 !.meas TRAN v2_pp PARAM v2_max-v2_min
"""
    run_asc = work_dir / f"{nome}.asc"
    run_asc.write_text(asc_mod + directives, encoding="utf-8")

    try:
      run_ltspice_batch(run_asc, work_dir)

      raw_file = work_dir / f"{nome}.raw"
      wave_csv = wave_dir / f"{nome}_waveform.csv"
      df_wave = export_raw_to_csv(raw_file, wave_csv)

      log_file = work_dir / f"{nome}.log"
      meas = parse_meas_log(log_file)

      row = {
          "caso": nome,
          "freq_hz": freq,
          "vg": vg_expr,
          "v_pos": v_pos,
          "v_neg": v_neg,
          "v1_pp_sim": meas.get("v1_pp", float("nan")),
          "v2_pp_sim": meas.get("v2_pp", float("nan")),
          "n_campioni": len(df_wave),
          "waveform_csv": f"waveforms/{wave_csv.name}",
      }
      records.append(row)

      print(
          f"{nome:10s} | V1_pp={row['v1_pp_sim']:.5f} V,"
          f" V2_pp={row['v2_pp_sim']:.5f} V | salvati {len(df_wave)} campioni"
          f" in {wave_csv.name}"
      )
    finally:
      cleanup_run_files(run_asc, keep_log=keep_logs)

  if work_dir.exists() and not any(work_dir.iterdir()):
    work_dir.rmdir()

  df = pd.DataFrame(records)
  out_csv = out_dir / f"{sim_name}_res_sim.csv"
  df.to_csv(out_csv, index=False)
  print(f"\nSalvato riepilogo in: {out_csv}")
  print(f"Forme d'onda salvate in: {wave_dir}")


if __name__ == "__main__":
  main()