from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from LabPhysicsTools import FitPipeline

# ================= CONFIGURAZIONE ANALISI BODE SHAPER =================
INCLUDE_EXTRA_FREQ_POINTS = False  # False -> 13 punti ordinati (0.05 .. 2000 kHz)
FREQ_MIN_HZ = 1.0e2                # Filtro banda utile (es. None per nessun taglio basso)
FREQ_MAX_HZ = 9.0e5                # Filtro banda utile (es. None per nessun taglio alto)

GMAX_P0 = 0.47
GMAX_LIM = (0.01, 5.0)
F1_LIM = (500.0, 200.0e3)
F2_LIM = (500.0, 500.0e3)
F0_LIM = (500.0, 200.0e3)
R_LIM = (1.0, 50.0)

N_MC = 3000
DELTA_SCALE_MAX = 0.032  # ±3.2% sulle portate verticali V/div
RNG_SEED = 42

# Riferimenti nominali / simulazione (se disponibili, aggiorna pure i valori)
GMAX_TEOR = None  # es. float se noto da rete nominale
F1_TEOR = None
F2_TEOR = None
# ====================================================================

# Tabella "risposta in frequenza" dal logbook (foglio: formatore)
DF_BODE_SHAPER = pd.DataFrame({
    "freq_khz": [
        0.05, 0.20, 1.00, 3.00, 7.00, 12.90, 22.00, 50.00,
        100.00, 250.00, 500.00, 1000.00, 2000.00,
        10.00, 15.00, 12.909,
    ],
    "vin_pp_exp": [
        1.02, 1.02, 1.02, 1.02, 1.02, 1.02, 1.02, 1.02,
        1.03, 1.03, 1.05, 1.05, 1.05,
        1.02, 1.02, 1.02,
    ],
    "vdiv_in_V": [
        0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
        0.20, 0.20, 0.20, 0.20, 0.20,
        0.20, 0.20, 0.20,
    ],
    "vpp_out_exp": [
        0.0056, 0.0160, 0.0792, 0.2240, 0.4120, 0.4800, 0.4060, 0.2240,
        0.1190, 0.0488, 0.0264, 0.0144, 0.0096,
        0.4680, 0.4700, 0.4780,
    ],
    "vdiv_out_V": [
        0.020, 0.020, 0.020, 0.050, 0.057, 0.066, 0.066, 0.0328,
        0.020, 0.020, 0.020, 0.020, 0.020,
        0.065, 0.065, 0.065,
    ],
    "is_extra": [False] * 13 + [True, True, True],
})


def calcola_gain_db_e_err(
    vin: np.ndarray,
    vout: np.ndarray,
    vdiv_in: np.ndarray,
    vdiv_out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Calcola |H| lineare, |H| in dB e incertezza casuale su |H| [dB]."""
  h_lin = vout / vin
  g_db = 20.0 * np.log10(h_lin)

  err_vin = (0.1 * vdiv_in) / np.sqrt(3.0)
  err_vout = (0.1 * vdiv_out) / np.sqrt(3.0)
  err_h = h_lin * np.sqrt((err_vin / vin) ** 2 + (err_vout / vout) ** 2)
  err_g_db = (20.0 / np.log(10.0)) * (err_h / h_lin)
  return h_lin, g_db, err_g_db


def get_corr_by_names(res, name_1: str, name_2: str) -> float:
  """Restituisce la correlazione tra due parametri liberi da minuit_obj."""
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


def get_sub_cov(res, names: list[str]) -> np.ndarray:
  """Estrae la sottomatrice di covarianza per i parametri indicati."""
  m = res.minuit_obj
  cov_full = np.asarray(m.covariance, dtype=float)
  idxs = [list(m.parameters).index(n) for n in names]
  return cov_full[np.ix_(idxs, idxs)]


def calcola_f3db_shaper_2poli(f1: float, f2: float) -> float:
  """Trova f_-3dB rispetto al picco normalizzato dello shaper HP(f1)*LP(f2)."""
  r = max(f2 / f1, 1e-6)
  norm_sq = ((1.0 + r) / r) ** 2

  def eq_minus_3db(f: float) -> float:
    hp_sq = ((f / f1) ** 4) / (1.0 + (f / f1) ** 2)
    lp_sq = 1.0 / (1.0 + (f / f2) ** 2)
    return norm_sq * hp_sq * lp_sq - 0.5

  return float(brentq(eq_minus_3db, 1.0, 1.0e7))


def propaga_f3db_cas(f1: float, f2: float, cov_f1_f2: np.ndarray) -> float:
  """Propaga l'incertezza casuale su f_-3dB da (f1, f2) con covarianza."""
  h1 = 1.0e-5 * f1
  h2 = 1.0e-5 * f2
  df_df1 = (
      calcola_f3db_shaper_2poli(f1 + h1, f2) - calcola_f3db_shaper_2poli(f1 - h1, f2)
  ) / (2.0 * h1)
  df_df2 = (
      calcola_f3db_shaper_2poli(f1, f2 + h2) - calcola_f3db_shaper_2poli(f1, f2 - h2)
  ) / (2.0 * h2)
  grad = np.array([df_df1, df_df2], dtype=float)
  return float(np.sqrt(max(float(grad @ cov_f1_f2 @ grad), 0.0)))


def propaga_f1_f2_da_ortogonale_cas(
    f0: float, r: float, cov_f0_r: np.ndarray
) -> tuple[float, float, float]:
  """Propaga errori casuali su f1, f2 e f_-3dB da (f0, r) includendo cov(f0, r)."""
  sqrt_r = np.sqrt(r)
  g1 = np.array([1.0 / sqrt_r, -0.5 * f0 / (r * sqrt_r)], dtype=float)
  g2 = np.array([sqrt_r, 0.5 * f0 / sqrt_r], dtype=float)
  jac = np.vstack([g1, g2])
  cov_f1_f2 = jac @ cov_f0_r @ jac.T

  f1_err = float(np.sqrt(max(cov_f1_f2[0, 0], 0.0)))
  f2_err = float(np.sqrt(max(cov_f1_f2[1, 1], 0.0)))
  f3db_err = propaga_f3db_cas(f0 / sqrt_r, f0 * sqrt_r, cov_f1_f2)
  return f1_err, f2_err, f3db_err


# ==============================================================================
# 1. PREPARAZIONE DATI
# ==============================================================================
df_raw = DF_BODE_SHAPER.copy()
if not INCLUDE_EXTRA_FREQ_POINTS:
  df_raw = df_raw[~df_raw["is_extra"].astype(bool)].copy()

order = np.argsort(df_raw["freq_khz"].to_numpy(dtype=float))
df = df_raw.iloc[order].reset_index(drop=True)

freq_all = df["freq_khz"].to_numpy(dtype=float) * 1.0e3
vin_all = df["vin_pp_exp"].to_numpy(dtype=float)
vout_all = df["vpp_out_exp"].to_numpy(dtype=float)
vdiv_in_all = df["vdiv_in_V"].to_numpy(dtype=float)
vdiv_out_all = df["vdiv_out_V"].to_numpy(dtype=float)

mask_valid = np.ones(len(freq_all), dtype=bool)
if FREQ_MIN_HZ is not None:
  mask_valid &= freq_all >= float(FREQ_MIN_HZ)
if FREQ_MAX_HZ is not None:
  mask_valid &= freq_all <= float(FREQ_MAX_HZ)

f_fit = freq_all[mask_valid]
vin_fit = vin_all[mask_valid]
vout_fit = vout_all[mask_valid]
vdiv_in_fit = vdiv_in_all[mask_valid]
vdiv_out_fit = vdiv_out_all[mask_valid]

_, G_db_fit, err_G_db_fit = calcola_gain_db_e_err(
    vin_fit, vout_fit, vdiv_in_fit, vdiv_out_fit
)

# ==============================================================================
# 2. MODELLI DI FIT
# ==============================================================================
def modello_shaper_2poli_f1_f2(
    f: np.ndarray, g_max: float, f_1: float, f_2: float
) -> np.ndarray:
  f1_safe = np.maximum(np.asarray(f_1, dtype=float), 1.0e-3)
  f2_safe = np.maximum(np.asarray(f_2, dtype=float), 1.0e-3)
  gmax_safe = np.maximum(np.asarray(g_max, dtype=float), 1.0e-300)
  r_safe = np.maximum(f2_safe / f1_safe, 1.0e-6)
  ratio_safe = np.maximum((1.0 + r_safe) / r_safe, 1.0e-300)

  norm_db = 20.0 * np.log10(ratio_safe)
  hp_db = 10.0 * np.log10(((f / f1_safe) ** 2) / (1.0 + (f / f1_safe) ** 2))
  lp_db = -10.0 * np.log10(1.0 + (f / f2_safe) ** 2)
  return 20.0 * np.log10(gmax_safe) + norm_db + hp_db + lp_db


def modello_shaper_2poli_picco(
    f: np.ndarray, g_max: float, f_0: float, r: float
) -> np.ndarray:
  r_safe = np.maximum(np.asarray(r, dtype=float), 1.0e-6)
  f0_safe = np.maximum(np.asarray(f_0, dtype=float), 1.0e-3)
  gmax_safe = np.maximum(np.asarray(g_max, dtype=float), 1.0e-300)

  f_1 = f0_safe / np.sqrt(r_safe)
  f_2 = f0_safe * np.sqrt(r_safe)
  ratio_safe = np.maximum((1.0 + r_safe) / r_safe, 1.0e-300)

  norm_db = 20.0 * np.log10(ratio_safe)
  hp_db = 10.0 * np.log10(((f / f_1) ** 2) / (1.0 + (f / f_1) ** 2))
  lp_db = -10.0 * np.log10(1.0 + (f / f_2) ** 2)
  return 20.0 * np.log10(gmax_safe) + norm_db + hp_db + lp_db


# [A] Parametrizzazione diretta (G_max, f_1, f_2)
pip_f1f2 = FitPipeline(
    model=modello_shaper_2poli_f1_f2,
    param_names=["G_max", "f_1", "f_2"],
    p0=[GMAX_P0, 10.0e3, 15.5e3],
    limits={"G_max": GMAX_LIM, "f_1": F1_LIM, "f_2": F2_LIM},
    run_minos=True,
    verbose=True,
)
res_f1f2 = pip_f1f2.fit(f_fit, G_db_fit, err_y=err_G_db_fit)

gmax_a = float(res_f1f2["G_max"].valore)
gmax_a_cas = float(res_f1f2["G_max"].err_hesse)
f1_a = float(res_f1f2["f_1"].valore)
f1_a_cas = float(res_f1f2["f_1"].err_hesse)
f2_a = float(res_f1f2["f_2"].valore)
f2_a_cas = float(res_f1f2["f_2"].err_hesse)
f0_a = float(np.sqrt(f1_a * f2_a))
r_a = float(f2_a / f1_a)
f3db_a = calcola_f3db_shaper_2poli(f1_a, f2_a)
f3db_a_cas = propaga_f3db_cas(f1_a, f2_a, get_sub_cov(res_f1f2, ["f_1", "f_2"]))
rho_f1_f2 = get_corr_by_names(res_f1f2, "f_1", "f_2")

# [B] Parametrizzazione centrata sul picco (G_max, f_0, r = f_2/f_1)
pip_picco = FitPipeline(
    model=modello_shaper_2poli_picco,
    param_names=["G_max", "f_0", "r"],
    p0=[GMAX_P0, 12.3e3, 1.6],
    limits={"G_max": GMAX_LIM, "f_0": F0_LIM, "r": R_LIM},
    run_minos=True,
    verbose=True,
)
res_picco = pip_picco.fit(f_fit, G_db_fit, err_y=err_G_db_fit)

gmax_b = float(res_picco["G_max"].valore)
gmax_b_cas = float(res_picco["G_max"].err_hesse)
f0_b = float(res_picco["f_0"].valore)
f0_b_cas = float(res_picco["f_0"].err_hesse)
r_b = float(res_picco["r"].valore)
r_b_cas = float(res_picco["r"].err_hesse)
f1_b = float(f0_b / np.sqrt(r_b))
f2_b = float(f0_b * np.sqrt(r_b))
f3db_b = calcola_f3db_shaper_2poli(f1_b, f2_b)
f1_b_cas, f2_b_cas, f3db_b_cas = propaga_f1_f2_da_ortogonale_cas(
    f0_b, r_b, get_sub_cov(res_picco, ["f_0", "r"])
)
rho_f0_r = get_corr_by_names(res_picco, "f_0", "r")

# ==============================================================================
# 3. MONTE CARLO SISTEMATICO (PORTATE V/div ±3.2%)
# ==============================================================================
rng = np.random.default_rng(RNG_SEED)
scale_in_uniche = np.unique(vdiv_in_fit)
scale_out_uniche = np.unique(vdiv_out_fit)

pip_mc_a = FitPipeline(
    model=modello_shaper_2poli_f1_f2,
    param_names=["G_max", "f_1", "f_2"],
    p0=[gmax_a, f1_a, f2_a],
    limits={"G_max": GMAX_LIM, "f_1": F1_LIM, "f_2": F2_LIM},
    run_minos=False,
    verbose=False,
)
pip_mc_b = FitPipeline(
    model=modello_shaper_2poli_picco,
    param_names=["G_max", "f_0", "r"],
    p0=[gmax_b, f0_b, r_b],
    limits={"G_max": GMAX_LIM, "f_0": F0_LIM, "r": R_LIM},
    run_minos=False,
    verbose=False,
)

gmax_mc_a = np.empty(N_MC)
f1_mc_a = np.empty(N_MC)
f2_mc_a = np.empty(N_MC)
f3db_mc_a = np.empty(N_MC)

gmax_mc_b = np.empty(N_MC)
f0_mc_b = np.empty(N_MC)
r_mc_b = np.empty(N_MC)
f1_mc_b = np.empty(N_MC)
f2_mc_b = np.empty(N_MC)
f3db_mc_b = np.empty(N_MC)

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

    _, g_db_pert, _ = calcola_gain_db_e_err(
        vin_pert, vout_pert, vdiv_in_fit, vdiv_out_fit
    )

    ra = pip_mc_a.fit(f_fit, g_db_pert, err_y=err_G_db_fit)
    gmax_mc_a[i] = float(ra["G_max"].valore)
    f1_i, f2_i = float(ra["f_1"].valore), float(ra["f_2"].valore)
    f1_mc_a[i], f2_mc_a[i] = min(f1_i, f2_i), max(f1_i, f2_i)
    f3db_mc_a[i] = calcola_f3db_shaper_2poli(f1_mc_a[i], f2_mc_a[i])

    rb = pip_mc_b.fit(f_fit, g_db_pert, err_y=err_G_db_fit)
    gmax_mc_b[i] = float(rb["G_max"].valore)
    f0_i, r_i = float(rb["f_0"].valore), float(rb["r"].valore)
    f0_mc_b[i], r_mc_b[i] = f0_i, r_i
    f1_mc_b[i] = f0_i / np.sqrt(r_i)
    f2_mc_b[i] = f0_i * np.sqrt(r_i)
    f3db_mc_b[i] = calcola_f3db_shaper_2poli(f1_mc_b[i], f2_mc_b[i])

gmax_a_sis = float(np.std(gmax_mc_a, ddof=1))
f1_a_sis = float(np.std(f1_mc_a, ddof=1))
f2_a_sis = float(np.std(f2_mc_a, ddof=1))
f3db_a_sis = float(np.std(f3db_mc_a, ddof=1))

gmax_b_sis = float(np.std(gmax_mc_b, ddof=1))
f0_b_sis = float(np.std(f0_mc_b, ddof=1))
r_b_sis = float(np.std(r_mc_b, ddof=1))
f1_b_sis = float(np.std(f1_mc_b, ddof=1))
f2_b_sis = float(np.std(f2_mc_b, ddof=1))
f3db_b_sis = float(np.std(f3db_mc_b, ddof=1))


def fmt_khz(val: float, cas: float, sis: float) -> str:
  tot = np.hypot(cas, sis)
  return (
      f"{val / 1e3:.2f} +/- {cas / 1e3:.2f} (cas) +/- {sis / 1e3:.2f} (sis) "
      f"[tot: +/- {tot / 1e3:.2f}] kHz"
  )


def fmt_gmax(val: float, cas: float, sis: float) -> str:
  tot = np.hypot(cas, sis)
  db_val = 20.0 * np.log10(val)
  return (
      f"{val:.4f} +/- {cas:.4f} (cas) +/- {sis:.4f} (sis) "
      f"[tot: +/- {tot:.4f}] ({db_val:.2f} dB)"
  )


# ==============================================================================
# 4. RIEPILOGO
# ==============================================================================
print("\n" + "=" * 78)
print(
    f"RIEPILOGO BODE SHAPER 2 POLI (N={len(f_fit)} punti, "
    f"banda [{f_fit.min()/1e3:.2f}, {f_fit.max()/1e3:.1f}] kHz, MC N={N_MC})"
)
print("=" * 78)

print(
    f"\n[A] Parametrizzazione (G_max, f_1, f_2) — chi2/dof = {res_f1f2.chi2_rid:.3f}:"
)
print(f"    G_max  = {fmt_gmax(gmax_a, gmax_a_cas, gmax_a_sis)}")
print(f"    f_1    = {fmt_khz(f1_a, f1_a_cas, f1_a_sis)}")
print(f"    f_2    = {fmt_khz(f2_a, f2_a_cas, f2_a_sis)}")
print(f"    f_-3dB = {fmt_khz(f3db_a, f3db_a_cas, f3db_a_sis)}")
print(f"    f_0(der)= {f0_a / 1e3:.2f} kHz | r(der) = {r_a:.3f} | corr(f_1, f_2) = {rho_f1_f2:+.3f}")

print(
    f"\n[B] Riparametrizzazione (G_max, f_0, r) — chi2/dof = {res_picco.chi2_rid:.3f}:"
)
print(f"    G_max  = {fmt_gmax(gmax_b, gmax_b_cas, gmax_b_sis)}")
print(f"    f_0    = {fmt_khz(f0_b, f0_b_cas, f0_b_sis)}")
print(
    f"    r      = {r_b:.3f} +/- {r_b_cas:.3f} (cas) +/- {r_b_sis:.3f} (sis) "
    f"[tot: +/- {np.hypot(r_b_cas, r_b_sis):.3f}]"
)
print(f"    f_1(der)= {fmt_khz(f1_b, f1_b_cas, f1_b_sis)}")
print(f"    f_2(der)= {fmt_khz(f2_b, f2_b_cas, f2_b_sis)}")
print(f"    f_-3dB = {fmt_khz(f3db_b, f3db_b_cas, f3db_b_sis)}")
print(f"    corr(f_0, r) = {rho_f0_r:+.3f}")
print("=" * 78)