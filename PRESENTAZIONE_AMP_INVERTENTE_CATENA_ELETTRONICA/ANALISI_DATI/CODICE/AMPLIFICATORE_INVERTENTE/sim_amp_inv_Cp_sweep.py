from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd
from simulazioni_ltspice import (
    cleanup_run_files,
    export_raw_to_csv,
    load_and_clean_asc,
    parse_meas_log,
    run_ltspice_batch,
    set_voltage_sources,
)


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


def build_cp_cases(
    cp_values_pf: list[float],
    freq_khz: float = 478.0,
    vin_pp_exp: float = 1.02,
    vpp_out_exp: float = 3.24,
    a_db_exp: float = 9.76,
    v_div: str = "500 mV",
    v_pos: float = 14.94,
    v_neg: float = -14.938,
    phase_deg: float = 0.0,
) -> list[dict[str, object]]:
  """Costruisce i casi di sweep di Cp a frequenza fissa."""
  casi: list[dict[str, object]] = []
  freq_hz = float(freq_khz) * 1000.0
  v_amp = vin_pp_exp / 2.0
  vg_expr = f"SINE(0 {v_amp:.6g} {freq_hz:g} 0 0 {phase_deg:g})"

  for idx, cp_pf in enumerate(cp_values_pf, start=1):
    cp_f = float(cp_pf) * 1e-12
    nome = f"cp_{idx:02d}_{cp_pf:g}pF".replace(".", "p")
    casi.append({
        "nome": nome,
        "cp_pf": float(cp_pf),
        "cp_f": cp_f,
        "vg_expr": vg_expr,
        "v_pos": v_pos,
        "v_neg": v_neg,
        "freq_khz": float(freq_khz),
        "freq_hz": freq_hz,
        "vin_pp_exp": vin_pp_exp,
        "v_div": v_div,
        "vpp_out_exp": float(vpp_out_exp),
        "a_db_exp": float(a_db_exp),
    })
  return casi


def main() -> None:
  # ========= DATI DA MODIFICARE PER LO SWEEP DI Cp =========
  sim_name = "sim_amp_inv_sweep_cp_478kHz"
  circuit_name = "amplificatore_invertente"
  param_cp_name = "Cp"  # nel condensatore dello schema .asc deve esserci {Cp}

  # Frequenza fissa dello sweep (478.0 kHz)
  freq_khz = 478.0
  vin_pp_exp = 1.02
  vpp_out_exp = 3.24
  a_db_exp = 9.76
  v_div = "500 mV"

  v_pos = 14.94
  v_neg = -14.938
  phase_deg = 0.0
  save_waveforms = True  # True se vuoi salvare i CSV per allineamento/fit fase

  # Valori di Cp [pF] da testare alla stessa frequenza
  cp_values_pf = [0.0, 1.0, 2.0, 3.0, 4.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0]
  # ==========================================================

  script_dir = Path(__file__).resolve().parent
  sim_root = Path(
      "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
      "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/ANALISI_DATI/SIMULAZIONI"
  )
  base_asc_path = sim_root / f"{circuit_name}.asc"
  if not base_asc_path.exists():
    raise FileNotFoundError(f"File .asc non trovato: {base_asc_path}")

  base_asc = load_and_clean_asc(base_asc_path)

  work_dir = script_dir / f"sim_batch_{sim_name}"
  out_dir = script_dir.parent / "SIMULAZIONI" / sim_name
  wave_dir = out_dir / "waveforms"

  work_dir.mkdir(parents=True, exist_ok=True)
  out_dir.mkdir(parents=True, exist_ok=True)
  if save_waveforms:
    wave_dir.mkdir(parents=True, exist_ok=True)

  casi = build_cp_cases(
      cp_values_pf=cp_values_pf,
      freq_khz=freq_khz,
      vin_pp_exp=vin_pp_exp,
      vpp_out_exp=vpp_out_exp,
      a_db_exp=a_db_exp,
      v_div=v_div,
      v_pos=v_pos,
      v_neg=v_neg,
      phase_deg=phase_deg,
  )

  keep_logs = False
  records: list[dict[str, object]] = []

  for caso in casi:
    nome = str(caso["nome"])
    cp_pf_run = float(caso["cp_pf"])
    cp_f_run = float(caso["cp_f"])
    vg_expr = str(caso["vg_expr"])
    v_pos_run = float(caso["v_pos"])
    v_neg_run = float(caso["v_neg"])
    freq_run = float(caso["freq_hz"])
    freq_khz_run = float(caso["freq_khz"])

    periodo = 1.0 / freq_run
    t_start = 0.0
    t_stop = 8.0 * periodo  # 8 periodi per esaurire il transitorio iniziale
    t_from = 4.0 * periodo
    dt_max = periodo / 300.0

    asc_mod = set_voltage_sources(
        base_asc, vg=vg_expr, v_pos=v_pos_run, v_neg=v_neg_run
    )
    asc_mod = set_param_directive(asc_mod, param_cp_name, cp_f_run)

    directives = (
        f"\nTEXT -336 220 Left 2 !.options plotwinsize=0\n"
        f"TEXT -336 250 Left 2 !.save V(CH1) V(CH2)\n"
        f"TEXT -336 280 Left 2 !.tran {t_start:.6e} {t_stop:.6e} 0 {dt_max:.6e}\n"
        f"TEXT -336 310 Left 2 !.meas TRAN v1_max MAX V(CH1) FROM"
        f" {t_from:.6e} TO {t_stop:.6e}\n"
        f"TEXT -336 340 Left 2 !.meas TRAN v1_min MIN V(CH1) FROM"
        f" {t_from:.6e} TO {t_stop:.6e}\n"
        f"TEXT -336 370 Left 2 !.meas TRAN v1_pp PARAM v1_max-v1_min\n"
        f"TEXT -336 400 Left 2 !.meas TRAN v2_max MAX V(CH2) FROM"
        f" {t_from:.6e} TO {t_stop:.6e}\n"
        f"TEXT -336 430 Left 2 !.meas TRAN v2_min MIN V(CH2) FROM"
        f" {t_from:.6e} TO {t_stop:.6e}\n"
        f"TEXT -336 460 Left 2 !.meas TRAN v2_pp PARAM v2_max-v2_min\n"
    )
    run_asc = work_dir / f"{nome}.asc"
    run_asc.write_text(asc_mod + directives, encoding="utf-8")

    try:
      run_ltspice_batch(run_asc, work_dir)

      raw_file = work_dir / f"{nome}.raw"
      log_file = work_dir / f"{nome}.log"
      meas = parse_meas_log(log_file)

      v1_sim = meas.get("v1_pp", float("nan"))
      v2_sim = meas.get("v2_pp", float("nan"))

      gain_sim = (
          (v2_sim / v1_sim)
          if (np.isfinite(v1_sim) and v1_sim > 0 and np.isfinite(v2_sim))
          else float("nan")
      )
      a_db_sim = (
          (20.0 * np.log10(gain_sim))
          if (np.isfinite(gain_sim) and gain_sim > 0)
          else float("nan")
      )

      wave_rel = ""
      if save_waveforms:
        wave_csv = wave_dir / f"{nome}_waveform.csv"
        export_raw_to_csv(raw_file, wave_csv)
        wave_rel = f"waveforms/{wave_csv.name}"

      records.append({
          "caso": nome,
          "cp_pf": cp_pf_run,
          "cp_f": cp_f_run,
          "freq_khz": freq_khz_run,
          "freq_hz": freq_run,
          "t_start_s": t_start,
          "t_stop_s": t_stop,
          "t_from_s": t_from,
          "vg": vg_expr,
          "v_pos": v_pos_run,
          "v_neg": v_neg_run,
          "vin_pp_exp": vin_pp_exp,
          "v1_pp_sim": v1_sim,
          "vpp_out_exp": vpp_out_exp,
          "v2_pp_sim": v2_sim,
          "diff_vpp_out": vpp_out_exp - v2_sim,
          "gain_sim": gain_sim,
          "a_db_exp": a_db_exp,
          "a_db_sim": a_db_sim,
          "diff_a_db": a_db_exp - a_db_sim,
          "v_div": v_div,
          "waveform_csv": wave_rel,
      })

      print(
          f"{nome:14s} | Cp={cp_pf_run:5.1f} pF | f={freq_khz_run:6.1f} kHz | "
          f"V2_sim={v2_sim:6.4f} V (exp {vpp_out_exp:5.2f} V) | "
          f"A_sim={a_db_sim:6.2f} dB (exp {a_db_exp:5.2f} dB)"
      )
    finally:
      cleanup_run_files(run_asc, keep_log=keep_logs)

  if work_dir.exists() and not any(work_dir.iterdir()):
    work_dir.rmdir()

  df = pd.DataFrame(records)
  out_csv = out_dir / f"risultati_{sim_name}.csv"
  df.to_csv(out_csv, index=False)
  print(f"\nSalvato riepilogo sweep Cp in: {out_csv}")


if __name__ == "__main__":
  main()