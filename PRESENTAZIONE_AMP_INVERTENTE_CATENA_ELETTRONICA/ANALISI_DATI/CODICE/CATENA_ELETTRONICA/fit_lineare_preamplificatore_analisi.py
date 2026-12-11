from __future__ import annotations

from pathlib import Path
import warnings
import LabPhysicsTools as lpt
import numpy as np
import pandas as pd
from componenti_catena import get_component_params
from waveform_sync_plot import (
    DEFAULT_BASE_DIR,
    run_ltspice_circuit,
)

# ================= CONFIGURAZIONE PREAMPLIFICATORE =================
SCRIPT_DIR = Path(__file__).resolve().parent
SIM_ROOT = DEFAULT_BASE_DIR / "ANALISI_DATI/SIMULAZIONI"

RUN_LTSIM = True
T_MAX_FIT_US = 11.5  # Soglia temporale per includere/escludere punti (se presente T_us)
M_P0 = 5.23e-3       # [V/pC] stima iniziale pendenza

N_MC = 3000
DELTA_SCALE_MAX = 0.032  # ±3.2% sulle portate verticali V/div
RNG_SEED = 42
# ===================================================================

# Tabella "Linearità" dal logbook (foglio: preamplificatore)
# Colonne: Freq Input, T [us], Qin [pC], Vmax_pre [V], V/div [mV]
DF_LINEARITA = pd.DataFrame({
    "freq_input_str": [
        "500 Hz", "500 Hz", "500 Hz",
        "200 Hz", "200 Hz", "200 Hz", "200 Hz", "200 Hz", "200 Hz", "200 Hz",
    ],
    "T_us": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
    "Qin_pC": [
        30.337730, 45.506595, 60.675461,
        75.844326, 91.013191, 106.182056, 121.350921, 136.519786, 151.688652, 166.857517,
    ],
    "Vmax_pre_V": [0.166, 0.244, 0.327, 0.407, 0.485, 0.563, 0.640, 0.725, 0.798, 0.875],
    "Vdiv_mV": [25.2, 35.6, 48.8, 61.0, 71.0, 81.0, 91.0, 106.0, 116.0, 128.0],
})


def calcola_err_casuale_scala(vdiv_v: np.ndarray) -> np.ndarray:
  """Incertezza casuale da lettura su scala V/div (distribuzione rettangolare)."""
  return np.sqrt(1.0 / 3.0) * 0.1 * vdiv_v


def fmt_cas_sis_tot(
    val: float, err_cas: float, err_sis: float, scale: float = 1.0, unit: str = ""
) -> str:
  """Formatta valore con errore casuale, sistematico e totale."""
  err_tot = float(np.hypot(err_cas, err_sis))
  s_val = val * scale
  s_cas = err_cas * scale
  s_sis = err_sis * scale
  s_tot = err_tot * scale
  u_str = f" {unit}" if unit else ""
  return (
      f"{s_val:.5f} +/- {s_cas:.5f} (cas) +/- {s_sis:.5f} (sis) "
      f"[tot: +/- {s_tot:.5f}]{u_str}"
  )


def simula_picchi_preamp_ltspice(
    df_lin: pd.DataFrame,
    sim_root: Path,
    script_dir: Path,
) -> pd.DataFrame:
  """Esegue preamplificatore.asc per ciascun punto e restituisce i risultati completi."""
  v_pulse_amp = -1.02
  t_delay = 20.0e-6
  t_rise = 5.0e-9
  t_period = 5.0e-3
  t_stop = 800.0e-6
  dt_max = 50.0e-9

  v_plus = 14.999
  v_minus = -15.005
  circuit_params = get_component_params("preamplificatore")

  asc_candidates = [
      sim_root / "preamplificatore.asc",
      script_dir / "preamplificatore.asc",
      DEFAULT_BASE_DIR / "preamplificatore.asc",
  ]

  records: list[dict[str, object]] = []

  for idx, row in df_lin.iterrows():
    t_pulse = float(row["T_us"]) * 1e-6
    sources_run = {
        "VG": (
            f"PULSE(0 {v_pulse_amp:g} {t_delay:g} {t_rise:g} {t_rise:g} "
            f"{t_pulse:g} {t_period:g})"
        ),
        "V+": v_plus,
        "V-": v_minus,
    }
    directives = (
        f"\nTEXT -336 220 Left 2 !.options plotwinsize=0\n"
        f"TEXT -336 250 Left 2 !.save V(CH1) V(CH2)\n"
        f"TEXT -336 280 Left 2 !.tran 0 {t_stop:.6e} 0 {dt_max:.6e}\n"
        f"TEXT -336 310 Left 2 !.meas TRAN vout_base AVG V(CH2) FROM 0 TO {0.8*t_delay:.6e}\n"
        f"TEXT -336 340 Left 2 !.meas TRAN vout_max MAX V(CH2) FROM {t_delay:.6e} TO {t_stop:.6e}\n"
        f"TEXT -336 370 Left 2 !.meas TRAN t_peak FIND time WHEN V(CH2)=vout_max\n"
        f"TEXT -336 400 Left 2 !.meas TRAN vout_amp PARAM vout_max-vout_base\n"
    )
    run_name = f"impulso_T{t_pulse*1e6:g}us"
    wave_csv = (
        sim_root / "sim_preamplificatore/waveforms" / f"{run_name}_waveform.csv"
    )

    run_ltspice_circuit(
        asc_candidates=asc_candidates,
        run_name=run_name,
        sources=sources_run,
        circuit_params=circuit_params,
        directives=directives,
        work_dir=script_dir / "sim_batch_preamp",
        wave_csv=wave_csv,
    )

    v_max_sim = float("nan")
    v_base_sim = float("nan")
    v_amp_sim = float("nan")
    t_peak_sim_us = float("nan")
    n_samples = 0

    if wave_csv.exists():
      df_w = pd.read_csv(wave_csv)
      n_samples = len(df_w)
      time_col = next(
          (c for c in df_w.columns if "time" in c.lower()),
          df_w.columns[0] if len(df_w.columns) > 0 else None,
      )
      ch2_col = next(
          (
              c
              for c in df_w.columns
              if "ch2" in c.lower() or "vout" in c.lower()
          ),
          None,
      )
      if ch2_col is not None:
        v_ch2 = df_w[ch2_col].to_numpy(dtype=float)
        v_max_sim = float(np.max(v_ch2))
        if time_col is not None:
          t_arr = df_w[time_col].to_numpy(dtype=float)
          pre_m = t_arr <= (0.8 * t_delay)
          if np.any(pre_m):
            v_base_sim = float(np.mean(v_ch2[pre_m]))
          post_m = (t_arr >= t_delay) & (t_arr <= t_stop)
          if np.any(post_m):
            t_sub = t_arr[post_m]
            v_sub = v_ch2[post_m]
            i_pk = int(np.argmax(v_sub))
            v_max_sim = float(v_sub[i_pk])
            t_peak_sim_us = float(t_sub[i_pk]) * 1e6
        if np.isfinite(v_max_sim) and np.isfinite(v_base_sim):
          v_amp_sim = v_max_sim - v_base_sim

    records.append({
        "idx": idx,
        "run_name": run_name,
        "wave_csv": str(wave_csv),
        "n_samples": n_samples,
        "T_us": float(row["T_us"]),
        "Qin_pC": float(row["Qin_pC"]),
        "Vmax_exp_V": float(row["Vmax_pre_V"]),
        "Vbase_sim_V": v_base_sim,
        "Vmax_sim_V": v_max_sim,
        "Vamp_sim_V": v_amp_sim,
        "t_peak_sim_us": t_peak_sim_us,
    })

  return pd.DataFrame(records)


def main() -> None:
  df = DF_LINEARITA.copy()
  x_all = df["Qin_pC"].to_numpy(dtype=float)
  y_all = df["Vmax_pre_V"].to_numpy(dtype=float)
  vdiv_all = df["Vdiv_mV"].to_numpy(dtype=float) * 1e-3  # [V]
  err_y_all = calcola_err_casuale_scala(vdiv_all)

  if "T_us" in df.columns:
    mask_fit = df["T_us"].to_numpy(dtype=float) <= T_MAX_FIT_US
  else:
    mask_fit = np.ones(len(x_all), dtype=bool)

  x_fit, y_fit, ey_fit = x_all[mask_fit], y_all[mask_fit], err_y_all[mask_fit]
  vdiv_fit = vdiv_all[mask_fit]
  err_x_fit = np.zeros_like(x_fit)

  def retta_linearita_preamp(
      q_in: np.ndarray, m: float, q: float
  ) -> np.ndarray:
    return m * q_in + q

  pip_lin = lpt.FitPipeline(
      model=retta_linearita_preamp,
      param_names=["m", "q"],
      p0=[M_P0, 0.0],
      run_minos=True,
      verbose=False,
  )
  res_lin = pip_lin.fit(
      x_fit, y_fit, err_x=err_x_fit, err_y=ey_fit, odr_lin_Newton=True
  )

  m_fit = float(res_lin["m"].valore)
  m_cas = float(res_lin["m"].err_hesse)
  q_fit = float(res_lin["q"].valore)
  q_cas = float(res_lin["q"].err_hesse)
  cf_pf = 1.0 / m_fit
  cf_cas_pf = cf_pf * (m_cas / m_fit)

  rng = np.random.default_rng(RNG_SEED)
  scale_uniche = np.unique(vdiv_fit)
  pip_mc = lpt.FitPipeline(
      model=retta_linearita_preamp,
      param_names=["m", "q"],
      p0=[m_fit, q_fit],
      run_minos=False,
      verbose=False,
  )

  m_mc = np.empty(N_MC, dtype=float)
  q_mc = np.empty(N_MC, dtype=float)
  cf_mc = np.empty(N_MC, dtype=float)

  with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for i in range(N_MC):
      y_pert = y_fit.copy()
      for s in scale_uniche:
        y_pert[vdiv_fit == s] *= 1.0 + rng.uniform(
            -DELTA_SCALE_MAX, DELTA_SCALE_MAX
        )
      rmc = pip_mc.fit(
          x_fit, y_pert, err_x=err_x_fit, err_y=ey_fit, odr_lin_Newton=True
      )
      m_i = float(rmc["m"].valore)
      q_i = float(rmc["q"].valore)
      m_mc[i] = m_i
      q_mc[i] = q_i
      cf_mc[i] = 1.0 / m_i

  m_sis = float(np.std(m_mc, ddof=1))
  q_sis = float(np.std(q_mc, ddof=1))
  cf_sis_pf = float(np.std(cf_mc, ddof=1))

  comp = get_component_params("preamplificatore")
  cf_nom_pf = float(comp.get("Cf", comp.get("Cpre", float("nan")))) * 1e12

  df_sim = pd.DataFrame()
  if RUN_LTSIM:
    df_sim = simula_picchi_preamp_ltspice(df, SIM_ROOT, SCRIPT_DIR)

  print("\n" + "=" * 92)
  print("RISULTATI SIMULAZIONE LTSPICE & ANALISI LINEARITÀ PREAMPLIFICATORE")
  print("=" * 92)

  if not df_sim.empty:
    print("\n--- Dettaglio per singolo punto simulato ---")
    for _, r in df_sim.iterrows():
      v_max_s = float(r["Vmax_sim_V"])
      v_base_s = float(r["Vbase_sim_V"])
      v_amp_s = float(r["Vamp_sim_V"])
      t_pk_s = float(r["t_peak_sim_us"])
      v_exp = float(r["Vmax_exp_V"])
      diff_mv = (v_exp - v_max_s) * 1e3 if np.isfinite(v_max_s) else float("nan")
      print(
          f"  [{r['run_name']:14s}] T={r['T_us']:4.1f} us | Qin={r['Qin_pC']:7.3f} pC | "
          f"Vbase_sim={v_base_s*1e3:+7.3f} mV | Vmax_sim={v_max_s:7.5f} V | "
          f"Vamp_sim={v_amp_s:7.5f} V | t_peak={t_pk_s:6.2f} us | "
          f"Exp-Sim={diff_mv:+6.2f} mV | N={int(r['n_samples'])}"
      )

    valid_sim = df_sim["Vmax_sim_V"].to_numpy(dtype=float)
    if np.all(np.isfinite(valid_sim)):
      pip_sim = lpt.FitPipeline(
          model=retta_linearita_preamp,
          param_names=["m", "q"],
          p0=[M_P0, 0.0],
          run_minos=False,
          verbose=False,
      )
      res_sim_fit = pip_sim.fit(
          x_fit,
          valid_sim[mask_fit],
          err_x=err_x_fit,
          err_y=ey_fit,
          odr_lin_Newton=True,
      )
      m_sim = float(res_sim_fit["m"].valore)
      q_sim = float(res_sim_fit["q"].valore)
      cf_sim_pf = 1.0 / m_sim

      diff_fit_mv = (y_all[mask_fit] - valid_sim[mask_fit]) * 1e3
      rms_sim_mv = float(np.sqrt(np.mean(diff_fit_mv**2)))
      max_abs_diff_mv = float(np.max(np.abs(diff_fit_mv)))

      print("\n--- Fit lineare sui dati simulati (punti fittati) ---")
      print(f"  m_sim        = {m_sim*1e3:.5f} +/- {float(res_sim_fit['m'].err_hesse)*1e3:.5f} mV/pC")
      print(f"  q_sim        = {q_sim:.5f} +/- {float(res_sim_fit['q'].err_hesse):.5f} V")
      print(f"  Cf_sim (1/m) = {cf_sim_pf:.4f} pF")
      print("\n--- Confronto Sperimentale vs Simulazione (punti fittati) ---")
      print(f"  RMS(Exp - Sim)     = {rms_sim_mv:.3f} mV")
      print(f"  max|Exp - Sim|     = {max_abs_diff_mv:.3f} mV")

  print("\n--- Fit lineare sperimentale + Monte Carlo scala (±3.2%) ---")
  print(f"  Pendenza m         = {fmt_cas_sis_tot(m_fit, m_cas, m_sis, scale=1e3, unit='mV/pC')}")
  print(f"  Intercetta q       = {fmt_cas_sis_tot(q_fit, q_cas, q_sis, scale=1.0, unit='V')}")
  print(f"  Cf derivata (1/m)  = {fmt_cas_sis_tot(cf_pf, cf_cas_pf, cf_sis_pf, scale=1.0, unit='pF')}")
  if np.isfinite(cf_nom_pf):
    print(f"  Cf nominale        = {cf_nom_pf:.2f} pF")
  print(
      f"  chi2 / dof         = {float(res_lin.chi2):.2f} / {int(res_lin.dof)} "
      f"(chi2_rid = {float(res_lin.chi2_rid):.3f}, p = {float(res_lin.p_value):.3f})"
  )
  print("=" * 92 + "\n")


if __name__ == "__main__":
  main()