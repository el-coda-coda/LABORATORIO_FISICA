from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd

from componenti_catena import get_component_params
from simulazioni_ltspice import (
    cleanup_run_files,
    export_raw_to_csv,
    load_and_clean_asc,
    parse_meas_log,
    run_ltspice_batch,
    set_voltage_sources,
)

R_IN_OHM = 67.243e3


def set_param_directives(asc_text: str, params: dict[str, float]) -> str:
  """Aggiorna o aggiunge tutte le direttive `.param <nome> = <valore>` nell'ASC."""
  out = asc_text
  y_pos = 160
  for param_name, value_si in params.items():
    pattern = re.compile(
        rf"^(\s*TEXT\s+[^\r\n]*!\.param\s+{re.escape(param_name)}\s*=).*$",
        flags=re.MULTILINE | re.IGNORECASE,
    )
    new_line = rf"\g<1>{value_si:.6e}"
    if pattern.search(out):
      out = pattern.sub(new_line, out, count=1)
    else:
      out += f"\nTEXT -336 {y_pos} Left 2 !.param {param_name}={value_si:.6e}"
      y_pos += 30
  return out + "\n"


def _compute_case_pulse_amp(
    t_width_s: float,
    qin_pc: float,
    vin_explicit: float | None,
    default_amp: float,
    r_in_ohm: float = R_IN_OHM,
) -> float:
  """Ricava l'ampiezza impulsiva (negativa se impulso negativo) per il caso."""
  if vin_explicit is not None and np.isfinite(vin_explicit):
    amp = float(vin_explicit)
    if default_amp < 0 and amp > 0:
      return -amp
    return amp

  if (
      np.isfinite(qin_pc)
      and np.isfinite(t_width_s)
      and t_width_s > 0.0
      and r_in_ohm > 0.0
  ):
    mag = abs(float(qin_pc) * 1e-12 * float(r_in_ohm) / float(t_width_s))
    return -mag if default_amp < 0 else mag

  return float(default_amp)


def build_linearity_cases(
    lin_table: list[tuple[float, ...]],
    v_pulse_amp: float = -1.02,
    t_delay: float = 10.0e-6,
    t_rise: float = 5.0e-9,
    v_pos: float = 14.999,
    v_neg: float = -15.005,
    r_in_ohm: float = R_IN_OHM,
) -> list[dict[str, object]]:
  """Costruisce i casi di linearità con tensione dedicata per ciascuna riga."""
  casi: list[dict[str, object]] = []

  for idx, row in enumerate(lin_table, start=1):
    if len(row) < 5:
      raise ValueError(
          f"Riga {idx} non valida in lin_table (attesi almeno 5 valori): {row}"
      )

    freq_hz = float(row[0])
    t_us = float(row[1])
    qin_pc = float(row[2])
    vout_exp = float(row[3])
    vdiv_out = float(row[4])
    vin_explicit = float(row[5]) if len(row) >= 6 and row[5] is not None else None

    t_width_s = t_us * 1e-6
    t_period_s = 1.0 / freq_hz
    case_v_pulse = _compute_case_pulse_amp(
        t_width_s=t_width_s,
        qin_pc=qin_pc,
        vin_explicit=vin_explicit,
        default_amp=v_pulse_amp,
        r_in_ohm=r_in_ohm,
    )

    t_str = f"{t_us:.3f}".rstrip("0").rstrip(".").replace(".", "p")
    v_str = f"{abs(case_v_pulse)*1e3:.0f}mV"
    nome = f"lin_{idx:02d}_T{t_str}us_{v_str}"

    vg_expr = (
        f"PULSE(0 {case_v_pulse:g} {t_delay:g} {t_rise:g} {t_rise:g} "
        f"{t_width_s:g} {t_period_s:g})"
    )

    t_stop = max(120.0e-6, t_delay + t_width_s + 100.0e-6)
    dt_max = min(20.0e-9, t_width_s / 50.0)

    casi.append({
        "nome": nome,
        "idx": idx,
        "freq_hz": freq_hz,
        "t_us": t_us,
        "t_width_s": t_width_s,
        "qin_pc": qin_pc,
        "v_pulse_amp": case_v_pulse,
        "vout_exp": vout_exp,
        "vdiv_out": vdiv_out,
        "vg_expr": vg_expr,
        "v_pos": float(v_pos),
        "v_neg": float(v_neg),
        "t_delay": float(t_delay),
        "t_stop": t_stop,
        "dt_max": dt_max,
    })
  return casi


def peak_from_wave_df(
    df_wave: pd.DataFrame, node: str, t_delay: float
) -> tuple[float, float, float]:
  """Fallback da CSV: calcola (V_base, V_max, dV_peak) per il nodo richiesto."""
  t_col = next((c for c in ["time_s", "time", "t"] if c in df_wave.columns), None)
  v_col = next(
      (c for c in [f"V({node})", f"{node}_V", node] if c in df_wave.columns),
      None,
  )
  if t_col is None or v_col is None:
    return float("nan"), float("nan"), float("nan")

  t_arr = df_wave[t_col].to_numpy(dtype=float)
  v_arr = df_wave[v_col].to_numpy(dtype=float)
  if v_arr.size == 0:
    return float("nan"), float("nan"), float("nan")

  pre_mask = t_arr < (0.9 * t_delay)
  v_base = float(np.mean(v_arr[pre_mask])) if np.any(pre_mask) else float(v_arr[0])
  v_max = float(np.max(v_arr))
  return v_base, v_max, v_max - v_base


def main() -> None:
  # ========= DATI DA MODIFICARE PER SIMULAZIONE =========
  sim_name = "sim_catena_bias_linearita_4us"
  circuit_name = "catena_completa_bias"

  # Parametri dei componenti da componenti_catena.py (include R1, RF, RB con bias)
  circuit_params = get_component_params("catena_completa_bias")

  v_pulse_amp = -1.02  # ampiezza di fallback se Qin/T o Vin non sono disponibili
  t_delay = 10.0e-6    # ritardo inizio impulso [s]
  t_rise = 5.0e-9      # tempo di salita/discesa [s]
  v_pos = 14.999
  v_neg = -15.005

  # Tuple: (Freq [Hz], T [us], Qin [pC], Vout [V], V/div [V])
  # Opzionale 6° elemento: Vin [V] esplicito; se omesso viene ricavato da Qin e T.
  lin_table: list[tuple[float, ...]] = [
      (250, 4, 30.3991226851276, 0.378, 0.05),
      (250, 4, 603.2523941490796, 7.445, 1),
      (250, 4, 60.4381326956278, 0.752, 0.1),
#      (250, 3.999, 60.9050008268747, 0.75896, 0.106),
      (250, 4.001, 120.1843142952254, 1.506, 0.2),
      (250, 4, 240.3224127418467, 2.98, 0.5),
      (250, 4.001, 361.1539102101223, 4.48, 1),
      (250, 4, 480.6521079810493, 5.965, 1),
  ]
  # ====================================================

  script_dir = Path(__file__).resolve().parent
  sim_root = Path(
      "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
      "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/ANALISI_DATI/SIMULAZIONI"
  )
  base_asc_path = sim_root / f"{circuit_name}.asc"
  if not base_asc_path.exists():
    base_asc_path = script_dir / f"{circuit_name}.asc"
  if not base_asc_path.exists():
    raise FileNotFoundError(f"File .asc non trovato: {base_asc_path}")

  base_asc = load_and_clean_asc(base_asc_path)

  work_dir = script_dir / f"sim_batch_{sim_name}"
  out_dir = sim_root / sim_name
  wave_dir = out_dir / "waveforms"

  work_dir.mkdir(parents=True, exist_ok=True)
  out_dir.mkdir(parents=True, exist_ok=True)
  wave_dir.mkdir(parents=True, exist_ok=True)

  casi = build_linearity_cases(
      lin_table=lin_table,
      v_pulse_amp=v_pulse_amp,
      t_delay=t_delay,
      t_rise=t_rise,
      v_pos=v_pos,
      v_neg=v_neg,
      r_in_ohm=R_IN_OHM,
  )

  keep_logs = True
  records: list[dict[str, object]] = []

  for caso in casi:
    nome = str(caso["nome"])
    freq_run = float(caso["freq_hz"])
    t_us_run = float(caso["t_us"])
    qin_run = float(caso["qin_pc"])
    v_pulse_run = float(caso["v_pulse_amp"])
    vout_exp = float(caso["vout_exp"])
    vdiv_out = float(caso["vdiv_out"])
    vg_expr = str(caso["vg_expr"])
    t_del_run = float(caso["t_delay"])
    t_stop_run = float(caso["t_stop"])
    dt_max_run = float(caso["dt_max"])
    t_base_end = 0.9 * t_del_run

    asc_mod = set_voltage_sources(
        base_asc,
        vg=vg_expr,
        v_pos=float(caso["v_pos"]),
        v_neg=float(caso["v_neg"]),
    )
    asc_mod = set_param_directives(asc_mod, circuit_params)

    directives = (
        f"\nTEXT -336 420 Left 2 !.options plotwinsize=0\n"
        f"TEXT -336 450 Left 2 !.save V(CH1) V(CH2)\n"
        f"TEXT -336 480 Left 2 !.tran 0 {t_stop_run:.6e} 0 {dt_max_run:.6e}\n"
        f"TEXT -336 510 Left 2 !.meas TRAN v2_base AVG V(CH2) FROM 0 TO {t_base_end:.6e}\n"
        f"TEXT -336 540 Left 2 !.meas TRAN v2_max MAX V(CH2) FROM {t_del_run:.6e} TO {t_stop_run:.6e}\n"
        f"TEXT -336 570 Left 2 !.meas TRAN v2_dv PARAM v2_max-v2_base\n"
        f"TEXT -336 600 Left 2 !.meas TRAN v1_min MIN V(CH1) FROM {t_del_run:.6e} TO {t_stop_run:.6e}\n"
    )

    run_asc = work_dir / f"{nome}.asc"
    run_asc.write_text(asc_mod + directives, encoding="utf-8")

    try:
      run_ltspice_batch(run_asc, work_dir)

      raw_file = work_dir / f"{nome}.raw"
      wave_csv = wave_dir / f"{nome}_waveform.csv"
      df_wave = export_raw_to_csv(raw_file, wave_csv)

      log_file = work_dir / f"{nome}.log"
      meas = parse_meas_log(log_file) if log_file.exists() else {}

      v2_base = meas.get("v2_base", float("nan"))
      v2_max = meas.get("v2_max", float("nan"))
      v2_dv = meas.get("v2_dv", float("nan"))

      if not (
          np.isfinite(v2_base) and np.isfinite(v2_max) and np.isfinite(v2_dv)
      ):
        v2_base, v2_max, v2_dv = peak_from_wave_df(df_wave, "CH2", t_del_run)

      records.append({
          "caso": nome,
          "freq_hz": freq_run,
          "T_us": t_us_run,
          "Qin_pC": qin_run,
          "Vin_pulse_sim_V": v_pulse_run,
          "Vout_exp_V": vout_exp,
          "Vdiv_V": vdiv_out,
          "V2_base_sim_V": v2_base,
          "V2_max_sim_V": v2_max,
          "V2_dV_sim_V": v2_dv,
          "diff_dV_V": vout_exp - v2_dv,
          "diff_max_V": vout_exp - v2_max,
          "ratio_exp_sim_dV": vout_exp / v2_dv if v2_dv != 0 else float("nan"),
          "vg": vg_expr,
          "n_campioni": len(df_wave),
          "waveform_csv": f"waveforms/{wave_csv.name}",
      })

      print(
          f"{nome:22s} | Vin={v_pulse_run:6.2f} V | T={t_us_run:5.3f} us | "
          f"Qin={qin_run:6.2f} pC | Vout_exp={vout_exp:6.3f} V | "
          f"dV_sim={v2_dv:6.3f} V | diff={vout_exp - v2_dv:+6.3f} V"
      )
    finally:
      cleanup_run_files(run_asc, keep_log=keep_logs)

  if work_dir.exists() and not any(work_dir.iterdir()):
    work_dir.rmdir()

  df = pd.DataFrame(records)
  out_csv = out_dir / f"risultati_{sim_name}.csv"
  df.to_csv(out_csv, index=False)
  print(f"\nSalvato riepilogo linearità (con bias) in: {out_csv}")
  print(f"Forme d'onda salvate in: {wave_dir}")


if __name__ == "__main__":
  main()