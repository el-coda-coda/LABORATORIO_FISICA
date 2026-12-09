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


def build_freq_cases(
    freq_table: list[tuple[float, float, float, float, float, float]],
    cp_pf: float = 0.0,
    param_cp_name: str = "Cp",
    v_pos: float = 14.999,
    v_neg: float = -15.005,
    phase_deg: float = 0.0,
) -> list[dict[str, object]]:
    """
    Costruisce i casi di risposta in frequenza a partire da:
    (freq_khz, vpp_in_exp, vdiv_in, vpp_out_exp, vdiv_out, a_db_exp)
    """
    casi: list[dict[str, object]] = []
    cp_f = float(cp_pf) * 1e-12

    for idx, (freq_khz, vpp_in_exp, vdiv_in, vpp_out_exp, vdiv_out, a_db_exp) in enumerate(
        freq_table, start=1
    ):
        freq_hz = float(freq_khz) * 1000.0
        v_amp = float(vpp_in_exp) / 2.0
        nome = f"freq_{idx:02d}"
        vg_expr = f"SINE(0 {v_amp:.6g} {freq_hz:g} 0 0 {phase_deg:g})"

        casi.append({
            "nome": nome,
            "param_cp_name": param_cp_name,
            "cp_pf": float(cp_pf),
            "cp_f": cp_f,
            "vg_expr": vg_expr,
            "v_pos": float(v_pos),
            "v_neg": float(v_neg),
            "freq_khz": float(freq_khz),
            "freq_hz": freq_hz,
            "vin_pp_exp": float(vpp_in_exp),
            "vdiv_in": float(vdiv_in),
            "vpp_out_exp": float(vpp_out_exp),
            "vdiv_out": float(vdiv_out),
            "a_db_exp": float(a_db_exp),
        })
    return casi


def main() -> None:
    # ========= DATI DA MODIFICARE PER SIMULAZIONE =========
    cp_pf = 0.0  # capacità parassita esterna opzionale [pF] (se presente {Cp} nell'.asc)
    param_cp_name = "Cp"
    cp_tag = f"{cp_pf:g}pF".replace(".", "p")

    sim_name = f"sim_catena_no_bias_freq_{cp_tag}"
    circuit_name = "catena_completa_no_bias"
    v_pos = 14.999
    v_neg = -15.005
    phase_deg = 0.0
    save_waveforms = False  # imposta True per salvare anche i CSV delle forme d'onda

    # Parametri dei componenti della catena completa senza bias
    circuit_params = get_component_params(
        "catena_completa_bias",
        overrides={
            "R1": 9.98e3,
            "RF": 99.0e3,
        },
    )
    circuit_params.pop("RB", None)
    if cp_pf > 0.0:
        circuit_params[param_cp_name] = float(cp_pf) * 1e-12

    # Tabella risposta in frequenza:
    # (frequenza [kHz], Vpp IN [V], V/div IN [V], Vpp OUT [V], V/div OUT [V], A[dB])
    freq_table = [
        (0.01,   1.02, 0.2, 10.5,   2.0,    20.25178255),
        (0.0285, 1.02, 0.2, 10.5,   2.0,    20.25178255),
        (0.081,  1.02, 0.2, 10.5,   2.0,    20.25178255),
        (0.231,  1.02, 0.2, 10.5,   2.0,    20.25178255),
        (0.658,  1.02, 0.2, 10.4,   2.0,    20.16866335),
        (1.87,   1.02, 0.2, 10.2,   2.0,    20.0),
        (5.34,   1.04, 0.2,  8.8,   2.0,    18.54898666),
        (15.2,   1.04, 0.2,  4.2,   1.0,    12.12431902),
        (43.3,   1.04, 0.2,  0.806, 0.112,  -2.21396595),
        (123.3,  1.04, 0.2,  0.096, 0.02,  -20.6952421),
        (351.0,  1.05, 0.2,  0.0088, 0.02, -41.5341325),
        (1000.0, 1.05, 0.2,  0.0008, 0.02, -62.3619862),
        (600.0,  1.05, 0.2,  0.0032, 0.02, -50.3207864),
        (6.6,    1.04, 0.2,  8.06,  1.12,   17.78603405),
        (7.0,    1.04, 0.2,  7.84,  1.12,   17.54565447),
        (7.6,    1.04, 0.2,  7.53,  1.12,   17.19523274),
        (7.49,   1.04, 0.2,  7.58,  1.12,   17.25271733),  # freq. taglio (-3 dB)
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
    if save_waveforms:
        wave_dir.mkdir(parents=True, exist_ok=True)

    casi = build_freq_cases(
        freq_table=freq_table,
        cp_pf=cp_pf,
        param_cp_name=param_cp_name,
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
        vin_pp_exp = float(caso["vin_pp_exp"])
        vpp_out_exp = float(caso["vpp_out_exp"])
        a_db_exp = float(caso["a_db_exp"])

        periodo = 1.0 / freq_run
        t_start = 0.0
        # Almeno 6 periodi per esaurire il transitorio iniziale (tau_pre ~ 148 us)
        n_periodi = max(6.0, np.ceil(1.5e-3 / periodo))
        t_stop = n_periodi * periodo
        t_from = (n_periodi - 2.0) * periodo
        dt_max = periodo / 300.0

        asc_mod = set_voltage_sources(
            base_asc, vg=vg_expr, v_pos=v_pos_run, v_neg=v_neg_run
        )
        asc_mod = set_param_directives(asc_mod, circuit_params)

        directives = (
            f"\nTEXT -336 420 Left 2 !.options plotwinsize=0\n"
            f"TEXT -336 450 Left 2 !.save V(CH1) V(CH2)\n"
            f"TEXT -336 480 Left 2 !.tran {t_start:.6e} {t_stop:.6e} 0 {dt_max:.6e}\n"
            f"TEXT -336 510 Left 2 !.meas TRAN v1_max MAX V(CH1) FROM {t_from:.6e} TO {t_stop:.6e}\n"
            f"TEXT -336 540 Left 2 !.meas TRAN v1_min MIN V(CH1) FROM {t_from:.6e} TO {t_stop:.6e}\n"
            f"TEXT -336 570 Left 2 !.meas TRAN v1_pp PARAM v1_max-v1_min\n"
            f"TEXT -336 600 Left 2 !.meas TRAN v2_max MAX V(CH2) FROM {t_from:.6e} TO {t_stop:.6e}\n"
            f"TEXT -336 630 Left 2 !.meas TRAN v2_min MIN V(CH2) FROM {t_from:.6e} TO {t_stop:.6e}\n"
            f"TEXT -336 660 Left 2 !.meas TRAN v2_pp PARAM v2_max-v2_min\n"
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
                "vdiv_in_V": caso["vdiv_in"],
                "vpp_out_exp": vpp_out_exp,
                "v2_pp_sim": v2_sim,
                "diff_vpp_out": vpp_out_exp - v2_sim,
                "vdiv_out_V": caso["vdiv_out"],
                "gain_sim": gain_sim,
                "a_db_exp": a_db_exp,
                "a_db_sim": a_db_sim,
                "diff_a_db": a_db_exp - a_db_sim,
                "waveform_csv": wave_rel,
            })

            print(
                f"{nome:7s} | f={freq_khz_run:8.4g} kHz | "
                f"Vin={vin_pp_exp:4.2f} V | Vout_exp={vpp_out_exp:6.4f} V2_sim={v2_sim:6.4f} | "
                f"A_exp={a_db_exp:6.2f} dB A_sim={a_db_sim:6.2f} dB"
            )
        finally:
            cleanup_run_files(run_asc, keep_log=keep_logs)

    if work_dir.exists() and not any(work_dir.iterdir()):
        work_dir.rmdir()

    df = pd.DataFrame(records)
    out_csv = out_dir / f"risultati_{sim_name}.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSalvato riepilogo risposta in frequenza in: {out_csv}")


if __name__ == "__main__":
    main()