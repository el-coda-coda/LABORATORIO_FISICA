from __future__ import annotations

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from LabPhysicsTools import FitPipeline
from componenti_catena import get_component_params
from waveform_sync_plot import DEFAULT_BASE_DIR

# ================= CONFIGURAZIONE ANALISI BODE PREAMPLIFICATORE =================
SIM_ROOT = DEFAULT_BASE_DIR / "ANALISI_DATI/SIMULAZIONI"
SIM_PREAMP_CSV = (
    SIM_ROOT
    / "sim_preamplificatore_freq"
    / "risultati_sim_preamplificatore_freq.csv"
)

INCLUDE_FT_POINTS = False  # False -> 14 punti ordinati da 0.01 a 1000 kHz
FREQ_MIN_HZ = None         # Eventuale taglio passa-alto in Hz (es. None -> tutti)
FREQ_MAX_HZ = None         # Eventuale taglio passa-basso in Hz (es. 300e3 per escludere 1 MHz)

A0_P0 = 12.15
A0_FIXED = None            # Se None usa la media del plateau (f <= 300 Hz); altrimenti float
A0_LIM = (1.0, 50.0)
FT_P0 = 1.08e3
FT_LIM = (10.0, 50.0e3)

FT_EXP_TAB = 1.07e3        # Punto sperimentale vicino al taglio -3 dB (1.07 kHz -> 18.68 dB)
N_MC = 3000
DELTA_SCALE_MAX = 0.032    # ±3.2% sulle portate verticali V/div
RNG_SEED = 42
# ==============================================================================

# Tabella "risposta in frequenza" dal logbook (foglio: preamplificatore)
DF_BODE_PREAMP = pd.DataFrame({
    "freq_khz": [
        0.01, 0.02, 0.10, 0.30, 0.60, 1.00, 1.50, 3.00,
        6.00, 10.00, 30.00, 100.00, 300.00, 1000.00,
        1.10, 1.07,
    ],
    "vin_pp_V": [
        1.02, 1.02, 1.03, 1.02, 1.02, 1.02, 1.02, 1.02,
        1.02, 1.02, 1.02, 1.03, 1.04, 1.05,
        1.02, 1.02,
    ],
    "vdiv_in_V": [
        0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
        0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
        0.20, 0.20,
    ],
    "vpp_out_V": [
        12.40, 12.40, 12.40, 12.00, 10.80, 9.12, 7.12, 4.20,
        2.18, 1.32, 0.444, 0.134, 0.0464, 0.0160,
        8.64, 8.76,
    ],
    "vdiv_out_V": [
        2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 1.00, 1.00,
        0.50, 0.20, 0.10, 0.02, 0.02, 0.02,
        2.00, 1.32,
    ],
    "A_dB_tab": [
        21.70, 21.70, 21.61, 21.41, 20.50, 19.03, 16.88, 12.29,
        6.60, 2.24, -7.22, -17.71, -27.01, -36.34,
        18.56, 18.68,
    ],
    "is_ft_extra": [False] * 14 + [True, True],
})


def get_corr_by_names(res, name_1: str, name_2: str) -> float:
  """Restituisce la correlazione tra due parametri liberi usando minuit_obj.covariance."""
  m = res.minuit_obj
  if m.covariance is None:
    return float("nan")
  try:
    corr_mat = np.asarray(m.covariance.correlation(), dtype=float)
    idx1 = list(m.parameters).index(name_1)
    idx2 = list(m.parameters).index(name_2)
    return float(corr_mat[idx1, idx2])
  except Exception:
    return float("nan")


def modello_bode_1polo(f: np.ndarray, a0: float, f_t: float) -> np.ndarray:
  a0_safe = np.maximum(np.asarray(a0, dtype=float), 1e-300)
  ft_safe = np.maximum(np.asarray(f_t, dtype=float), 1e-3)
  return 20.0 * np.log10(a0_safe) - 10.0 * np.log10(1.0 + (f / ft_safe) ** 2)


def carica_sim_preamp_da_csv(
    csv_path: Path,
    include_extra: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
  """Carica frequenza [Hz] e guadagno simulato [dB] dal CSV del preamplificatore."""
  if not csv_path.exists():
    return None, None

  df_sim = pd.read_csv(csv_path)
  if not include_extra and "is_ft_extra" in df_sim.columns:
    df_sim = df_sim[~df_sim["is_ft_extra"].astype(bool)].copy()

  if "freq_hz" in df_sim.columns:
    f_sim = df_sim["freq_hz"].to_numpy(dtype=float)
  elif "freq_khz" in df_sim.columns:
    f_sim = df_sim["freq_khz"].to_numpy(dtype=float) * 1.0e3
  else:
    return None, None

  if "a_db_sim" in df_sim.columns:
    g_db_sim = df_sim["a_db_sim"].to_numpy(dtype=float)
  elif {"v2_pp_sim", "v1_pp_sim"}.issubset(df_sim.columns):
    v1 = df_sim["v1_pp_sim"].to_numpy(dtype=float)
    v2 = df_sim["v2_pp_sim"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
      g_db_sim = 20.0 * np.log10(v2 / v1)
  else:
    return None, None

  return f_sim, g_db_sim


def fmt_par_khz(val: float, cas: float, sis: float) -> str:
  tot = np.hypot(cas, sis)
  return (
      f"{val / 1e3:.4f} +/- {cas / 1e3:.4f} (cas) +/- {sis / 1e3:.4f} (sis) "
      f"[tot: +/- {tot / 1e3:.4f}] kHz ({val:.1f} +/- {tot:.1f} Hz)"
  )


def fmt_par_us(val_s: float, cas_s: float, sis_s: float) -> str:
  tot_s = np.hypot(cas_s, sis_s)
  return (
      f"{val_s * 1e6:.2f} +/- {cas_s * 1e6:.2f} (cas) +/- {sis_s * 1e6:.2f} (sis) "
      f"[tot: +/- {tot_s * 1e6:.2f}] us"
  )


def main() -> None:
  # 1. Parametri nominali dal circuito
  comp = get_component_params("preamplificatore")
  rf_nom = float(comp.get("Rf", comp.get("Rpre", 825.14e3)))
  rin_nom = float(comp.get("Rin", comp.get("R_in", 67.243e3)))
  cpre_nom = float(comp.get("Cpre", comp.get("Cf", 180.0e-12)))

  a0_teor = rf_nom / rin_nom if np.isfinite(rf_nom) and np.isfinite(rin_nom) and rin_nom > 0 else float("nan")
  tau_teor = rf_nom * cpre_nom if np.isfinite(rf_nom) and np.isfinite(cpre_nom) else float("nan")
  ft_teor = 1.0 / (2.0 * np.pi * tau_teor) if np.isfinite(tau_teor) and tau_teor > 0 else float("nan")

  # 2. Preparazione dati sperimentali
  df_raw = DF_BODE_PREAMP.copy()
  if not INCLUDE_FT_POINTS:
    df_raw = df_raw[~df_raw["is_ft_extra"].astype(bool)].copy()

  order = np.argsort(df_raw["freq_khz"].to_numpy(dtype=float))
  df = df_raw.iloc[order].reset_index(drop=True)

  freq = df["freq_khz"].to_numpy(dtype=float) * 1.0e3
  vin = df["vin_pp_V"].to_numpy(dtype=float)
  vout = df["vpp_out_V"].to_numpy(dtype=float)
  vdiv_in = df["vdiv_in_V"].to_numpy(dtype=float)
  vdiv_out = df["vdiv_out_V"].to_numpy(dtype=float)

  mask_valid = np.ones(len(freq), dtype=bool)
  if FREQ_MIN_HZ is not None:
    mask_valid &= freq >= float(FREQ_MIN_HZ)
  if FREQ_MAX_HZ is not None:
    mask_valid &= freq <= float(FREQ_MAX_HZ)

  f_fit = freq[mask_valid]
  vin_fit = vin[mask_valid]
  vout_fit = vout[mask_valid]
  vdiv_in_fit = vdiv_in[mask_valid]
  vdiv_out_fit = vdiv_out[mask_valid]

  H_exp = vout_fit / vin_fit
  G_db_exp = 20.0 * np.log10(H_exp)

  err_vin_cas = (0.1 * vdiv_in_fit) / np.sqrt(3.0)
  err_vout_cas = (0.1 * vdiv_out_fit) / np.sqrt(3.0)
  err_H_cas = H_exp * np.sqrt(
      (err_vin_cas / vin_fit) ** 2 + (err_vout_cas / vout_fit) ** 2
  )
  err_G_db_cas = (20.0 / np.log(10.0)) * (err_H_cas / H_exp)
  err_f = (
      df["err_freq"].to_numpy(dtype=float)[order][mask_valid]
      if "err_freq" in df.columns
      else None
  )

  # Stima A0 di plateau a bassa frequenza (f <= 300 Hz) se A0_FIXED is None
  mask_plat = f_fit <= 300.0
  A0_plateau = (
      float(np.mean(H_exp[mask_plat]))
      if np.any(mask_plat)
      else float(H_exp[0])
  )
  A0_fix_val = float(A0_FIXED) if A0_FIXED is not None else A0_plateau

  # ============================================================================
  # MODELLO A: SINGOLO POLO CON A0 E f_t LIBERI
  # ============================================================================
  pip_1p = FitPipeline(
      model=modello_bode_1polo,
      param_names=["A0", "f_t"],
      p0=[A0_P0, FT_P0],
      limits={"A0": A0_LIM, "f_t": FT_LIM},
      run_minos=True,
      verbose=True,
  )
  res_1p = pip_1p.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_cas)

  A0_a = float(res_1p["A0"].valore)
  A0_a_cas = float(res_1p["A0"].err_hesse)
  ft_a = float(res_1p["f_t"].valore)
  ft_a_cas = float(res_1p["f_t"].err_hesse)
  rho_a0_ft = get_corr_by_names(res_1p, "A0", "f_t")

  tau_a = 1.0 / (2.0 * np.pi * ft_a)
  tau_a_cas = tau_a * (ft_a_cas / ft_a)
  cf_a = tau_a / rf_nom if np.isfinite(rf_nom) and rf_nom > 0 else float("nan")
  cf_a_cas = cf_a * (ft_a_cas / ft_a)

  # ============================================================================
  # MODELLO B: SINGOLO POLO CON A0 FISSATO (f_t LIBERO -> 1 PARAMETRO)
  # ============================================================================
  pip_fix_a0 = FitPipeline(
      model=modello_bode_1polo,
      param_names=["A0", "f_t"],
      p0=[A0_fix_val, FT_P0],
      limits={"f_t": FT_LIM},
      fixed={"A0": True},
      run_minos=True,
      verbose=True,
  )
  res_fix_a0 = pip_fix_a0.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_cas)

  ft_b = float(res_fix_a0["f_t"].valore)
  ft_b_cas = float(res_fix_a0["f_t"].err_hesse)
  tau_b = 1.0 / (2.0 * np.pi * ft_b)
  tau_b_cas = tau_b * (ft_b_cas / ft_b)
  cf_b = tau_b / rf_nom if np.isfinite(rf_nom) and rf_nom > 0 else float("nan")
  cf_b_cas = cf_b * (ft_b_cas / ft_b)

  # ============================================================================
  # MONTE CARLO SISTEMATICO UNIFICATO (PORTATA V/div ±3.2% SU ENTRAMBI I MODELLI)
  # ============================================================================
  rng = np.random.default_rng(RNG_SEED)
  scale_in_uniche = np.unique(vdiv_in_fit)
  scale_out_uniche = np.unique(vdiv_out_fit)

  pip_mc_a = FitPipeline(
      model=modello_bode_1polo,
      param_names=["A0", "f_t"],
      p0=[A0_a, ft_a],
      limits={"A0": A0_LIM, "f_t": FT_LIM},
      run_minos=False,
      verbose=False,
  )
  pip_mc_b = FitPipeline(
      model=modello_bode_1polo,
      param_names=["A0", "f_t"],
      p0=[A0_fix_val, ft_b],
      limits={"f_t": FT_LIM},
      fixed={"A0": True},
      run_minos=False,
      verbose=False,
  )

  A0_mc_a = np.empty(N_MC, dtype=float)
  ft_mc_a = np.empty(N_MC, dtype=float)
  tau_mc_a = np.empty(N_MC, dtype=float)

  A0_mc_b = np.empty(N_MC, dtype=float)
  ft_mc_b = np.empty(N_MC, dtype=float)
  tau_mc_b = np.empty(N_MC, dtype=float)

  with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for i in range(N_MC):
      vin_pert = vin_fit.copy()
      vout_pert = vout_fit.copy()
      for s in scale_in_uniche:
        vin_pert[vdiv_in_fit == s] *= 1.0 + rng.uniform(
            -DELTA_SCALE_MAX, DELTA_SCALE_MAX
        )
      for s in scale_out_uniche:
        vout_pert[vdiv_out_fit == s] *= 1.0 + rng.uniform(
            -DELTA_SCALE_MAX, DELTA_SCALE_MAX
        )

      H_pert = vout_pert / vin_pert
      G_db_pert = 20.0 * np.log10(H_pert)

      # [A]
      ra = pip_mc_a.fit(f_fit, G_db_pert, err_x=err_f, err_y=err_G_db_cas)
      a0_i = float(ra["A0"].valore)
      ft_i = float(ra["f_t"].valore)
      A0_mc_a[i] = a0_i
      ft_mc_a[i] = ft_i
      tau_mc_a[i] = 1.0 / (2.0 * np.pi * ft_i)

      # [B]
      if A0_FIXED is None:
        a0_fix_i = (
            float(np.mean(H_pert[mask_plat]))
            if np.any(mask_plat)
            else float(H_pert[0])
        )
        pip_mc_b._p0[0] = a0_fix_i
      else:
        a0_fix_i = A0_fix_val
      A0_mc_b[i] = a0_fix_i

      rb = pip_mc_b.fit(f_fit, G_db_pert, err_x=err_f, err_y=err_G_db_cas)
      ft_bi = float(rb["f_t"].valore)
      ft_mc_b[i] = ft_bi
      tau_mc_b[i] = 1.0 / (2.0 * np.pi * ft_bi)

  A0_a_sis = float(np.std(A0_mc_a, ddof=1))
  ft_a_sis = float(np.std(ft_mc_a, ddof=1))
  tau_a_sis = float(np.std(tau_mc_a, ddof=1))
  cf_a_sis = tau_a_sis / rf_nom if np.isfinite(rf_nom) and rf_nom > 0 else float("nan")

  A0_b_sis = float(np.std(A0_mc_b, ddof=1))
  ft_b_sis = float(np.std(ft_mc_b, ddof=1))
  tau_b_sis = float(np.std(tau_mc_b, ddof=1))
  cf_b_sis = tau_b_sis / rf_nom if np.isfinite(rf_nom) and rf_nom > 0 else float("nan")

  # ============================================================================
  # EVENTUALE FIT SUI DATI SIMULATI LTSPICE (SE IL CSV ESISTE)
  # ============================================================================
  f_sim, g_db_sim = carica_sim_preamp_da_csv(
      SIM_PREAMP_CSV, include_extra=INCLUDE_FT_POINTS
  )
  sim_fit_info = None
  if f_sim is not None and g_db_sim is not None:
    valid_sim = np.isfinite(f_sim) & np.isfinite(g_db_sim)
    if np.any(valid_sim):
      f_s = f_sim[valid_sim]
      g_s = g_db_sim[valid_sim]
      m_s = np.ones(len(f_s), dtype=bool)
      if FREQ_MIN_HZ is not None:
        m_s &= f_s >= float(FREQ_MIN_HZ)
      if FREQ_MAX_HZ is not None:
        m_s &= f_s <= float(FREQ_MAX_HZ)
      f_s, g_s = f_s[m_s], g_s[m_s]
      if len(f_s) >= 3:
        pip_sim = FitPipeline(
            model=modello_bode_1polo,
            param_names=["A0", "f_t"],
            p0=[A0_P0, FT_P0],
            limits={"A0": A0_LIM, "f_t": FT_LIM},
            run_minos=False,
            verbose=False,
        )
        res_sim = pip_sim.fit(f_s, g_s, err_y=np.full_like(g_s, 0.05))
        a0_s = float(res_sim["A0"].valore)
        ft_s = float(res_sim["f_t"].valore)
        tau_s = 1.0 / (2.0 * np.pi * ft_s)
        sim_fit_info = (a0_s, ft_s, tau_s)

  # ============================================================================
  # RIEPILOGO COMPLETO (CASUALE + SISTEMATICO MC + TOTALE)
  # ============================================================================
  print("\n" + "=" * 82)
  print(f"RIEPILOGO BODE PREAMPLIFICATORE 1 POLO (N={len(f_fit)} punti, MC N={N_MC})")
  print("=" * 82)
  print(
      f"Valori teorici nominali : A0 = {a0_teor:.2f} ({20 * np.log10(a0_teor):.2f} dB) | "
      f"f_t = {ft_teor / 1e3:.4f} kHz ({ft_teor:.1f} Hz) | "
      f"tau_f = {tau_teor * 1e6:.2f} us (C_pre = {cpre_nom * 1e12:.2f} pF)"
  )
  print(f"Taglio -3 dB tabella    : {FT_EXP_TAB / 1e3:.2f} kHz ({FT_EXP_TAB:.0f} Hz)")
  if sim_fit_info is not None:
    a0_s, ft_s, tau_s = sim_fit_info
    print(
        f"Fit simulazione LTspice : A0 = {a0_s:.3f} ({20 * np.log10(a0_s):.2f} dB) | "
        f"f_t = {ft_s / 1e3:.4f} kHz ({ft_s:.1f} Hz) | tau_f = {tau_s * 1e6:.2f} us"
    )

  print(
      f"\n[A] Modello a 1 polo (A0, f_t liberi) — chi2/dof = {res_1p.chi2_rid:.3f} (dof={int(res_1p.dof)}):"
  )
  print(
      f"    A0      = {A0_a:.3f} +/- {A0_a_cas:.3f} (cas) +/- {A0_a_sis:.3f} (sis) "
      f"[tot: +/- {np.hypot(A0_a_cas, A0_a_sis):.3f}] [{20 * np.log10(A0_a):.2f} dB]"
  )
  print(f"    f_t     = {fmt_par_khz(ft_a, ft_a_cas, ft_a_sis)}")
  print(f"    tau_f   = {fmt_par_us(tau_a, tau_a_cas, tau_a_sis)}")
  if np.isfinite(cf_a):
    print(
        f"    C_f     = {cf_a * 1e12:.2f} +/- {cf_a_cas * 1e12:.2f} (cas) +/- {cf_a_sis * 1e12:.2f} (sis) "
        f"[tot: +/- {np.hypot(cf_a_cas, cf_a_sis) * 1e12:.2f}] pF"
    )
  print(f"    corr(A0, f_t) = {rho_a0_ft:+.3f}")

  print(
      f"\n[B] Modello a 1 polo con A0 fissato = {A0_fix_val:.3f} ({20 * np.log10(A0_fix_val):.2f} dB) "
      f"— chi2/dof = {res_fix_a0.chi2_rid:.3f} (dof={int(res_fix_a0.dof)}):"
  )
  if A0_FIXED is None:
    print(f"    A0_plat = {A0_fix_val:.3f} +/- {A0_b_sis:.3f} (sis plateau MC)")
  print(f"    f_t     = {fmt_par_khz(ft_b, ft_b_cas, ft_b_sis)}")
  print(f"    tau_f   = {fmt_par_us(tau_b, tau_b_cas, tau_b_sis)}")
  if np.isfinite(cf_b):
    print(
        f"    C_f     = {cf_b * 1e12:.2f} +/- {cf_b_cas * 1e12:.2f} (cas) +/- {cf_b_sis * 1e12:.2f} (sis) "
        f"[tot: +/- {np.hypot(cf_b_cas, cf_b_sis) * 1e12:.2f}] pF"
    )
  print("=" * 82 + "\n")


if __name__ == "__main__":
  main()