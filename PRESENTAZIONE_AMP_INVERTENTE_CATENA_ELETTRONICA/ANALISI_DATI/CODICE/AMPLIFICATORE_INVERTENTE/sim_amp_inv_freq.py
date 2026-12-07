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


def build_freq_cases(
    freq_table: list[tuple[float, str, float, float]],
    cp_pf: float = 0.0,
    param_cp_name: str = "Cp",
    vin_pp_exp: float = 1.02022,
    v_pos: float = 14.94,
    v_neg: float = -14.938,
    phase_deg: float = 0.0,
) -> list[dict[str, object]]:
  """Costruisce i casi di risposta in frequenza a partire da (freq_khz, v_div, vpp_out_exp, a_db_exp) e Cp."""
  casi: list[dict[str, object]] = []
  v_amp = vin_pp_exp / 2.0
  cp_f = float(cp_pf) * 1e-12

  for idx, (freq_khz, v_div, vpp_out_exp, a_db_exp) in enumerate(
      freq_table, start=1
  ):
    freq_hz = float(freq_khz) * 1000.0
    nome = f"freq_{idx:02d}"
    vg_expr = f"SINE(0 {v_amp:.6g} {freq_hz:g} 0 0 {phase_deg:g})"
    casi.append({
        "nome": nome,
        "param_cp_name": param_cp_name,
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
  # ========= DATI DA MODIFICARE PER SIMULAZIONE =========
  cp_pf = 0.0  # capacità parassita esterna passata allo sweep [pF]
  param_cp_name = "Cp"  # nel condensatore dello schema .asc deve esserci {Cp}
  cp_tag = f"{cp_pf:g}pF".replace(".", "p")

  sim_name = f"sim_amp_inv_freq_{cp_tag}"
  circuit_name = "amplificatore_invertente"
  vin_pp_exp = 1.02  # Vpp d'ingresso stimato da Vpp_out / 10^(A_dB/20)
  v_pos = 14.94
  v_neg = -14.938
  phase_deg = 0.0
  save_waveforms = True  # imposta True se vuoi salvare anche i CSV delle forme d'onda

  # Tabella risposta in frequenza: (frequenza [kHz], V/div, Vpp OUT [V], A[dB])
  freq_table = [
      (0.1, "1 V", 4.60, 13.08),
      (0.2, "1 V", 4.60, 13.08),
      (0.4, "1 V", 4.56, 13.01),
      (0.7, "1 V", 4.60, 13.08),
      (1.4, "1 V", 4.60, 13.08),
      (2.7, "1 V", 4.60, 13.08),
      (5.2, "1 V", 4.60, 13.08),
      (10.0, "1 V", 4.60, 13.08),
      (19.3, "1 V", 4.60, 13.08),
      (37.3, "1 V", 4.60, 13.08),
      (72.0, "1 V", 4.56, 13.01),
      (138.9, "1 V", 4.48, 12.85),
      (268.3, "1 V", 4.12, 12.13),
      (517.9, "1 V", 3.16, 9.82),
      (1000.0, "1 V", 1.68, 4.33),
      (478.0, "500 mV", 3.24, 9.76),  # freq. taglio
  ]
  # ====================================================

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
  out_dir = sim_root / sim_name
  wave_dir = out_dir / "waveforms"

  work_dir.mkdir(parents=True, exist_ok=True)
  out_dir.mkdir(parents=True, exist_ok=True)
  if save_waveforms:
    wave_dir.mkdir(parents=True, exist_ok=True)

  casi = build_freq_cases(
      freq_table=freq_table,
      cp_pf=cp_pf,
      param_cp_name=param_cp_name,
      vin_pp_exp=vin_pp_exp,
      v_pos=v_pos,
      v_neg=v_neg,
      phase_deg=phase_deg,
  )

  keep_logs = False
  records: list[dict[str, object]] = []

  for caso in casi:
    nome = str(caso["nome"])
    cp_name_run = str(caso["param_cp_name"])
    cp_pf_run = float(caso["cp_pf"])
    cp_f_run = float(caso["cp_f"])
    vg_expr = str(caso["vg_expr"])
    v_pos_run = float(caso["v_pos"])
    v_neg_run = float(caso["v_neg"])
    freq_run = float(caso["freq_hz"])
    freq_khz_run = float(caso["freq_khz"])

    periodo = 1.0 / freq_run
    t_start = 0.0
    t_stop = 5.0 * periodo
    t_from = 3.0 * periodo
    dt_max = periodo / 300.0

    asc_mod = set_voltage_sources(
        base_asc, vg=vg_expr, v_pos=v_pos_run, v_neg=v_neg_run
    )
    asc_mod = set_param_directive(asc_mod, cp_name_run, cp_f_run)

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
      vpp_out_exp = float(caso["vpp_out_exp"])
      a_db_exp = float(caso["a_db_exp"])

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
          "v_div": caso["v_div"],
          "waveform_csv": wave_rel,
      })

      print(
          f"{nome:7s} | Cp={cp_pf_run:5.1f} pF | f={freq_khz_run:7.1f} kHz | "
          f"Vout_exp={vpp_out_exp:5.2f} V2_sim={v2_sim:6.4f} | "
          f"A_exp={a_db_exp:5.2f} dB A_sim={a_db_sim:6.2f} dB"
      )
    finally:
      cleanup_run_files(run_asc, keep_log=keep_logs)

  if work_dir.exists() and not any(work_dir.iterdir()):
    work_dir.rmdir()

  df = pd.DataFrame(records)
  out_csv = out_dir / f"risultati_{sim_name}.csv"
  df.to_csv(out_csv, index=False)
  print(f"\nSalvato riepilogo risposta in frequenza (Cp={cp_pf:g} pF) in: {out_csv}")


if __name__ == "__main__":
  main()