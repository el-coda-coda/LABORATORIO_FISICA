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


def build_vtc_cases(
    vtc_table: list[tuple[float, str, float, str]],
    cp_pf: float = 0.0,
    param_cp_name: str = "Cp",
    freq_hz: float = 1000.0,
    v_pos: float = 14.94,
    v_neg: float = -14.938,
    phase_deg: float = 0.0,
) -> list[dict[str, object]]:
  """Costruisce la lista dei casi VTC a partire da (vin_pp, vdiv_in, vout_pp, vdiv_out) e Cp."""
  casi: list[dict[str, object]] = []
  freq_str = f"{freq_hz:g}"
  cp_f = float(cp_pf) * 1e-12

  for idx, (vin_pp_exp, vdiv_in, vout_pp_exp, vdiv_out) in enumerate(
      vtc_table, start=1
  ):
    v_amp = vin_pp_exp / 2.0
    nome = f"vtc_{idx:02d}"
    vg_expr = f"SINE(0 {v_amp:.6g} {freq_str} 0 0 {phase_deg:.6g})"
    casi.append({
        "nome": nome,
        "param_cp_name": param_cp_name,
        "cp_pf": float(cp_pf),
        "cp_f": cp_f,
        "vg_expr": vg_expr,
        "v_pos": v_pos,
        "v_neg": v_neg,
        "phase_deg": phase_deg,
        "freq_hz": freq_hz,
        "vin_pp_exp": vin_pp_exp,
        "vdiv_in": vdiv_in,
        "vout_pp_exp": vout_pp_exp,
        "vdiv_out": vdiv_out,
    })
  return casi


def pp_from_wave_df(df_wave: pd.DataFrame, node: str, t_from: float) -> float:
  """Calcola Vpp dal CSV esportato filtrando t >= t_from (fallback se .meas dà nan)."""
  t_col = next((c for c in ["time_s", "time", "t"] if c in df_wave.columns), None)
  v_col = next(
      (c for c in [f"V({node})", f"{node}_V", node] if c in df_wave.columns),
      None,
  )
  if t_col is None or v_col is None:
    return float("nan")
  sub = df_wave[df_wave[t_col] >= t_from][v_col].to_numpy(dtype=float)
  if sub.size == 0:
    return float("nan")
  return float(np.max(sub) - np.min(sub))


def main() -> None:
  # ========= DATI DA MODIFICARE PER SIMULAZIONE =========
  sim_name = "sim_amp_inv_vtc"
  circuit_name = "amplificatore_invertente"
  cp_pf = 0.0  # capacità parassita esterna [pF]
  param_cp_name = "Cp"  # nel condensatore dello schema .asc deve esserci {Cp}
  freq_hz = 1000.0
  v_pos = 14.94
  v_neg = -14.938
  phase_deg = 180.0

  t_start = 0.0
  t_stop = 0.004

  # Tabella VTC: (Vin [V], V/div_in, Vout [V], V/div_out)
  vtc_table = [
      (0.21200, "50 mV", 0.9280, "200 mV"),
      (1.76000, "500 mV", 7.6800, "1V"),
      (3.26000, "500 mV", 14.4000, "2V"),
      (4.84000, "1 V", 21.8000, "5 V"),
      (6.48000, "1 V", 29.2000, "5 V"),
      (0.99200, "200 mV", 4.4000, "1 V"),
      (2.54000, "500 mV", 11.4000, "2 V"),
      (4.24000, "1 V", 19.0000, "5 V"),
      (5.85000, "1 V", 26.4000, "5 V"),
      (3.92000, "1 V", 17.8000, "5 V"),
      (5.52000, "1 V", 24.8000, "5 V"),
      (7.32000, "1 V", 29.4000, "5 V"),
      (7.84000, "1 V", 29.4000, "5 V"),
      (10.2000, "2 V", 28.8000, "5 V"),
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
  wave_dir.mkdir(parents=True, exist_ok=True)

  casi = build_vtc_cases(
      vtc_table=vtc_table,
      cp_pf=cp_pf,
      param_cp_name=param_cp_name,
      freq_hz=freq_hz,
      v_pos=v_pos,
      v_neg=v_neg,
      phase_deg=phase_deg,
  )

  keep_logs = True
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

    periodo = 1.0 / freq_run
    t_from = periodo
    dt_max = periodo / 2500.0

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
      wave_csv = wave_dir / f"{nome}_waveform.csv"
      df_wave = export_raw_to_csv(raw_file, wave_csv)

      log_file = work_dir / f"{nome}.log"
      meas = parse_meas_log(log_file) if log_file.exists() else {}

      v1_sim = meas.get("v1_pp", float("nan"))
      v2_sim = meas.get("v2_pp", float("nan"))
      if not np.isfinite(v1_sim):
        v1_sim = pp_from_wave_df(df_wave, "CH1", t_from)
      if not np.isfinite(v2_sim):
        v2_sim = pp_from_wave_df(df_wave, "CH2", t_from)

      vin_exp = float(caso["vin_pp_exp"])
      vout_exp = float(caso["vout_pp_exp"])

      records.append({
          "caso": nome,
          "cp_pf": cp_pf_run,
          "cp_f": cp_f_run,
          "freq_hz": freq_run,
          "t_start_s": t_start,
          "t_stop_s": t_stop,
          "t_from_s": t_from,
          "vg": vg_expr,
          "v_pos": v_pos_run,
          "v_neg": v_neg_run,
          "vin_pp_exp": vin_exp,
          "v1_pp_sim": v1_sim,
          "diff_v1_pp": vin_exp - v1_sim,
          "vout_pp_exp": vout_exp,
          "v2_pp_sim": v2_sim,
          "diff_v2_pp": vout_exp - v2_sim,
          "vdiv_in": caso["vdiv_in"],
          "vdiv_out": caso["vdiv_out"],
          "n_campioni": len(df_wave),
          "waveform_csv": f"waveforms/{wave_csv.name}",
      })

      print(
          f"{nome:7s} | Cp={cp_pf_run:5.1f} pF | t=[{t_start:.6g}, {t_stop:.6g}] s | "
          f"Vin_exp={vin_exp:7.4f} V1_sim={v1_sim:7.4f} | "
          f"Vout_exp={vout_exp:7.4f} V2_sim={v2_sim:7.4f}"
      )
    finally:
      cleanup_run_files(run_asc, keep_log=keep_logs)

  if work_dir.exists() and not any(work_dir.iterdir()):
    work_dir.rmdir()

  df = pd.DataFrame(records)
  out_csv = out_dir / f"risultati_{sim_name}.csv"
  df.to_csv(out_csv, index=False)
  print(f"\nSalvato riepilogo VTC (Cp={cp_pf:g} pF) in: {out_csv}")
  print(f"Forme d'onda VTC salvate in: {wave_dir}")


if __name__ == "__main__":
  main()