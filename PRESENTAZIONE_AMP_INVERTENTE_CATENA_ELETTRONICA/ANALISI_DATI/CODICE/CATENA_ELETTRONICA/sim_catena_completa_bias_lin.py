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


def build_linearity_cases(
    lin_table: list[tuple[float, float, float, float, float]],
    v_pulse_amp: float = -1.02,
    t_delay: float = 10.0e-6,
    t_rise: float = 5.0e-9,
    v_pos: float = 14.999,
    v_neg: float = -15.005,
) -> list[dict[str, object]]:
    """Costruisce i casi di linearità a partire da (freq_hz, T_us, Qin_pC, Vout_exp, Vdiv)."""
    casi: list[dict[str, object]] = []

    for idx, (freq_hz, t_us, qin_pc, vout_exp, vdiv_out) in enumerate(lin_table, start=1):
        t_width_s = float(t_us) * 1e-6
        t_period_s = 1.0 / float(freq_hz)
        nome = f"lin_T{t_us:g}us".replace(".", "p")

        vg_expr = (
            f"PULSE(0 {v_pulse_amp:g} {t_delay:g} {t_rise:g} {t_rise:g} "
            f"{t_width_s:g} {t_period_s:g})"
        )

        t_stop = max(120.0e-6, t_delay + t_width_s + 100.0e-6)
        dt_max = min(20.0e-9, t_width_s / 50.0)

        casi.append({
            "nome": nome,
            "idx": idx,
            "freq_hz": float(freq_hz),
            "t_us": float(t_us),
            "t_width_s": t_width_s,
            "qin_pc": float(qin_pc),
            "vout_exp": float(vout_exp),
            "vdiv_out": float(vdiv_out),
            "vg_expr": vg_expr,
            "v_pos": float(v_pos),
            "v_neg": float(v_neg),
            "t_delay": float(t_delay),
            "t_stop": t_stop,
            "dt_max": dt_max,
        })
    return casi


def peak_from_wave_df(df_wave: pd.DataFrame, node: str, t_delay: float) -> tuple[float, float, float]:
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
    sim_name = "sim_catena_bias_linearita"
    circuit_name = "catena_completa_bias"

    # Parametri dei componenti da componenti_catena.py (include R1, RF, RB con bias)
    circuit_params = get_component_params("catena_completa_bias")

    v_pulse_amp = -1.02  # ampiezza impulso di ingresso VG [V]
    t_delay = 10.0e-6    # ritardo inizio impulso [s]
    t_rise = 5.0e-9      # tempo di salita/discesa [s]
    v_pos = 14.999
    v_neg = -15.005

    # Tabella Linearità (CON BIAS): (Freq [Hz], T [us], Qin [pC], Vout [V], V/div [V])
    # Sostituisci i valori di Vout [V] e V/div [V] con quelli misurati con il bias attivo
    lin_table = [
        (2.0e3, 0.5436, 5.3225743882950, 0.09784, 0.02),
        (1.0e3, 1, 15.0776495758759, 0.186888, 0.026),
        (5.0e2, 2, 30.1188948379791, 0.3711, 0.05),
        (5.0e2, 3, 45.2916480666314, 0.556866, 0.077),
        (2.50e02, 3.999, 60.5458588992058, 0.743696, 0.106),
        (2.50e02, 4.983, 56.9104512541708, 0.925596, 0.126),
        (2.50e02, 5.965, 45.7725646455382, 1.098, 0.15),
        (2.50e02, 6.961, 53.4132861413083, 1.24932, 0.174),
        (2.50e02, 8, 121.3465873240124, 1.45768, 0.198),
        (2.50e02, 9, 136.5159462271448, 1.6284, 0.236),
        (2.50e02, 9.96, 76.4272184530505, 1.79928, 0.252),
        (2.50e02, 10.96, 84.1128150064767, 1.96176, 0.268),
        (2.50e02, 11.97, 91.8256620697373, 2.09568, 0.296),
        (2.50e02, 15, 227.5293222620564, 2.58222, 0.364),
        (2.50e02, 20, 303.3643709157400, 3.29078, 0.472),
        (2.50e02, 25, 379.2093494596356, 3.905, 0.55),
        (2.50e02, 30, 455.0538008851366, 4.3904, 0.64),
    ]
    
    lin_table = [
        (2.0e3, 0.5199, 7.8184447451779, 0.098, 0.02),
        (1.0e+03, 1, 15.1109802036175, 0.187512, 0.026),
        (5.0+02, 2, 30.1875421149697, 0.3714, 0.05),
        (5e+02, 3, 45.5011551717679, 0.559022, 0.077),
        (250e+02, 3.999, 60.6625283447662, 0.74624, 0.106),
        (1e+04, 4.983, 56.9104512541709, 0.92736, 0.126),
        (1e+04, 5.965, 45.7725646455383, 1.098, 0.15),
        (1e+04, 6.961, 53.4132861413084, 1.24932, 0.174),
        (1e+04, 8, 121.3465873240125, 1.46124, 0.198),
        (1e+04, 9, 136.5159462271448, 1.6284, 0.236),
        (1e+04, 9.96, 76.4272184530506, 1.79928, 0.252),
        (1e+04, 10.96, 84.1128150064768, 1.96176, 0.268),
        (1e+04, 11.97, 91.8256620697374, 2.09568, 0.296),
        (1e+04, 15, 227.5293222620566, 2.59168, 0.364),
        (1e+04, 20, 303.3643709157401, 3.304, 0.472),
        (1e+04, 25, 379.2093494596357, 3.905, 0.55),
        (1e+04, 30, 455.0538008851368, 4.3904, 0.64),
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
    )

    keep_logs = True
    records: list[dict[str, object]] = []

    for caso in casi:
        nome = str(caso["nome"])
        freq_run = float(caso["freq_hz"])
        t_us_run = float(caso["t_us"])
        qin_run = float(caso["qin_pc"])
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

            if not (np.isfinite(v2_base) and np.isfinite(v2_max) and np.isfinite(v2_dv)):
                v2_base, v2_max, v2_dv = peak_from_wave_df(df_wave, "CH2", t_del_run)

            records.append({
                "caso": nome,
                "freq_hz": freq_run,
                "T_us": t_us_run,
                "Qin_pC": qin_run,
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
                f"{nome:10s} | T={t_us_run:4.1f} us | Qin={qin_run:7.2f} pC | "
                f"Vout_exp={vout_exp:6.3f} V | dV_sim={v2_dv:6.3f} V (max={v2_max:6.3f} V) | "
                f"diff={vout_exp - v2_dv:+6.3f} V"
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