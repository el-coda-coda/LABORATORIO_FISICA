from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from LabPhysicsTools import FitPipeline

# ================= SWITCH CON / SENZA BIAS =================
USE_BIAS = False  # False -> catena senza bias | True -> catena con bias

SIM_ROOT = (
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "ANALISI_DATI/SIMULAZIONI"
)

A_PRE_SH = (825.14e3 / 67.243e3) * (81.114e3 / 968.5e3)

CONFIG_CATENA = {
    False: {
        "tag": "no_bias",
        "csv_path": (
            f"{SIM_ROOT}/sim_catena_no_bias_freq_0pF/"
            "risultati_sim_catena_no_bias_freq_0pF.csv"
        ),
        "a0_teor": A_PRE_SH * (1.0 + 99.0e3 / 9.98e3),
        "a0_p0": 10.2,
        "a0_fixed": None,  # Se None, usa la media del plateau a f <= 300 Hz; altrimenti un float
        "a0_lim": (1.0, 30.0),
        "f3db_exp_tab": 7.49e3,
    },
    True: {
        "tag": "bias",
        "csv_path": (
            f"{SIM_ROOT}/sim_catena_bias_freq_0pF/"
            "risultati_sim_catena_bias_freq_0pF.csv"
        ),
        "a0_teor": A_PRE_SH * (1.0 + 26.599e3 * (1.0 / 4.6359e3 + 1.0 / 148.6e3)),
        "a0_p0": 6.4,
        "a0_fixed": None,  # Se None, usa la media del plateau a f <= 300 Hz; altrimenti un float
        "a0_lim": (1.0, 25.0),
        "f3db_exp_tab": 7.49e3,
    },
}

cfg = CONFIG_CATENA[USE_BIAS]
# ===========================================================

# 1. Caricamento dati sperimentali + simulazione della catena completa
df = pd.read_csv(cfg["csv_path"])

A0_teor = float(cfg["a0_teor"])
tau_sh1 = 81.114e3 * 152.0e-12
tau_sh2 = 81.097e3 * 152.0e-12
fp1_teor = 1.0 / (2.0 * np.pi * tau_sh1)
fp2_teor = 1.0 / (2.0 * np.pi * tau_sh2)
fp_teor = np.sqrt(fp1_teor * fp2_teor)
f3db_teor = fp_teor * np.sqrt(np.sqrt(2.0) - 1.0)
f3db_exp_tab = float(cfg["f3db_exp_tab"])

freq = df["freq_hz"].to_numpy(dtype=float)
vin = df["vin_pp_exp"].to_numpy(dtype=float)
vout = df["vpp_out_exp"].to_numpy(dtype=float)
vdiv_in = df["vdiv_in_V"].to_numpy(dtype=float)
vdiv_out = df["vdiv_out_V"].to_numpy(dtype=float)

order = np.argsort(freq)
freq = freq[order]
vin = vin[order]
vout = vout[order]
vdiv_in = vdiv_in[order]
vdiv_out = vdiv_out[order]

mask_valid = np.ones(len(freq), dtype=bool)
#mask_valid = ((freq <=70E3) | (freq >= 200e3))#np.ones(len(freq_all), dtype=bool)

f_fit = freq[mask_valid]
vin_fit = vin[mask_valid]
vout_fit = vout[mask_valid]
vdiv_in_fit = vdiv_in[mask_valid]
vdiv_out_fit = vdiv_out[mask_valid]

# 2. Guadagno sperimentale |H| = Vout / Vin e modulo in dB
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

# Stima A0 di plateau a bassa frequenza (f <= 300 Hz) se a0_fixed is None
mask_plat = f_fit <= 300.0
A0_plateau = (
    float(np.mean(H_exp[mask_plat]))
    if np.any(mask_plat)
    else float(H_exp[0])
)
A0_fix_val = (
    float(cfg["a0_fixed"]) if cfg["a0_fixed"] is not None else A0_plateau
)

a0_p0 = float(cfg["a0_p0"])
a0_lim = cfg["a0_lim"]


# ==============================================================================
# FUNZIONI DI UTILITÀ E PROPAGAZIONE ERRORI
# ==============================================================================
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


def get_sub_cov(res, names: list[str]) -> np.ndarray:
  """Estrae la sottomatrice di covarianza per i parametri indicati."""
  m = res.minuit_obj
  cov_full = np.asarray(m.covariance, dtype=float)
  idxs = [list(m.parameters).index(n) for n in names]
  return cov_full[np.ix_(idxs, idxs)]


def calcola_f3db_2poli(f1: float, f2: float) -> float:
  return float(
      brentq(
          lambda f: (1.0 + (f / f1) ** 2) * (1.0 + (f / f2) ** 2) - 2.0,
          1.0,
          1e7,
      )
  )


def propaga_f3db_2poli_cas(
    f1: float, f2: float, cov_f1_f2: np.ndarray
) -> float:
  """Propaga l'incertezza casuale su f_-3dB da (f1, f2) includendo la covarianza."""
  h1 = 1e-5 * f1
  h2 = 1e-5 * f2
  df_df1 = (calcola_f3db_2poli(f1 + h1, f2) - calcola_f3db_2poli(f1 - h1, f2)) / (
      2.0 * h1
  )
  df_df2 = (calcola_f3db_2poli(f1, f2 + h2) - calcola_f3db_2poli(f1, f2 - h2)) / (
      2.0 * h2
  )
  grad = np.array([df_df1, df_df2], dtype=float)
  var_f3db = float(grad @ cov_f1_f2 @ grad)
  return float(np.sqrt(max(var_f3db, 0.0)))


def propaga_f1_f2_da_ortogonale_cas(
    f0: float, r: float, cov_f0_r: np.ndarray
) -> tuple[float, float, float]:
  """Propaga errori casuali su f1, f2 e f_-3dB da (f0, r) includendo cov(f0, r)."""
  sqrt_r = np.sqrt(r)
  # f1 = f0 * r^(-1/2) -> df1/df0 = 1/sqrt(r), df1/dr = -0.5 * f0 * r^(-3/2)
  g1 = np.array([1.0 / sqrt_r, -0.5 * f0 / (r * sqrt_r)], dtype=float)
  # f2 = f0 * r^(+1/2) -> df2/df0 = sqrt(r), df2/dr = +0.5 * f0 * r^(-1/2)
  g2 = np.array([sqrt_r, 0.5 * f0 / sqrt_r], dtype=float)

  J = np.vstack([g1, g2])  # Jacobiano 2x2 da (f0, r) a (f1, f2)
  cov_f1_f2 = J @ cov_f0_r @ J.T
  f1_err = float(np.sqrt(max(cov_f1_f2[0, 0], 0.0)))
  f2_err = float(np.sqrt(max(cov_f1_f2[1, 1], 0.0)))
  f3db_err = propaga_f3db_2poli_cas(f0 / sqrt_r, f0 * sqrt_r, cov_f1_f2)
  return f1_err, f2_err, f3db_err


# ==============================================================================
# MODELLO A: 2 POLI COINCIDENTI (A0 E f_p LIBERI -> -40 dB/dec)
# ==============================================================================
def modello_bode_2poli_deg(f: np.ndarray, a0: float, f_p: float) -> np.ndarray:
  return 20.0 * np.log10(a0) - 20.0 * np.log10(1.0 + (f / f_p) ** 2)


pip_2p = FitPipeline(
    model=modello_bode_2poli_deg,
    param_names=["A0", "f_p"],
    p0=[a0_p0, 12.0e3],
    limits={"A0": a0_lim, "f_p": (500.0, 200e3)},
    run_minos=True,
    verbose=True,
)
res_2p = pip_2p.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_cas)

A0_a = float(res_2p["A0"].valore)
A0_a_cas = float(res_2p["A0"].err_hesse)
fp_a = float(res_2p["f_p"].valore)
fp_a_cas = float(res_2p["f_p"].err_hesse)

k_3db_2p = np.sqrt(np.sqrt(2.0) - 1.0)
f3db_a = fp_a * k_3db_2p
f3db_a_cas = fp_a_cas * k_3db_2p

# ==============================================================================
# MODELLO B: 2 POLI DISTINTI (A0, f_1, f_2 LIBERI)
# ==============================================================================
def modello_bode_2poli_dist(
    f: np.ndarray, a0: float, f_1: float, f_2: float
) -> np.ndarray:
  return (
      20.0 * np.log10(a0)
      - 10.0 * np.log10(1.0 + (f / f_1) ** 2)
      - 10.0 * np.log10(1.0 + (f / f_2) ** 2)
  )


pip_3p = FitPipeline(
    model=modello_bode_2poli_dist,
    param_names=["A0", "f_1", "f_2"],
    p0=[a0_p0, 9.5e3, 17.0e3],
    limits={"A0": a0_lim, "f_1": (500.0, 200e3), "f_2": (500.0, 500e3)},
    run_minos=True,
    verbose=True,
)
res_3p = pip_3p.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_cas)

A0_b = float(res_3p["A0"].valore)
A0_b_cas = float(res_3p["A0"].err_hesse)
f1_b = float(res_3p["f_1"].valore)
f1_b_cas = float(res_3p["f_1"].err_hesse)
f2_b = float(res_3p["f_2"].valore)
f2_b_cas = float(res_3p["f_2"].err_hesse)
f3db_b = calcola_f3db_2poli(f1_b, f2_b)
f3db_b_cas = propaga_f3db_2poli_cas(
    f1_b, f2_b, get_sub_cov(res_3p, ["f_1", "f_2"])
)
rho_f1_f2 = get_corr_by_names(res_3p, "f_1", "f_2")

# ==============================================================================
# MODELLO C: 2 POLI DISTINTI CON A0 FISSATO (f_1, f_2 LIBERI -> 2 PARAMETRI)
# ==============================================================================
pip_fix_a0 = FitPipeline(
    model=modello_bode_2poli_dist,
    param_names=["A0", "f_1", "f_2"],
    p0=[A0_fix_val, 9.5e3, 17.0e3],
    limits={"f_1": (500.0, 200e3), "f_2": (500.0, 500e3)},
    fixed={"A0": True},
    run_minos=True,
    verbose=True,
)
res_fix_a0 = pip_fix_a0.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_cas)

f1_c = float(res_fix_a0["f_1"].valore)
f1_c_cas = float(res_fix_a0["f_1"].err_hesse)
f2_c = float(res_fix_a0["f_2"].valore)
f2_c_cas = float(res_fix_a0["f_2"].err_hesse)
f3db_c = calcola_f3db_2poli(f1_c, f2_c)
f3db_c_cas = propaga_f3db_2poli_cas(
    f1_c, f2_c, get_sub_cov(res_fix_a0, ["f_1", "f_2"])
)
rho_c_f1_f2 = get_corr_by_names(res_fix_a0, "f_1", "f_2")

# ==============================================================================
# MODELLO D: RIPARAMETRIZZAZIONE ORTOGONALE (A0, f_0 = sqrt(f1*f2), r = f2/f1)
# ==============================================================================
def modello_bode_2poli_ortogonale(
    f: np.ndarray, a0: float, f_0: float, r: float
) -> np.ndarray:
  f_1 = f_0 / np.sqrt(r)
  f_2 = f_0 * np.sqrt(r)
  return (
      20.0 * np.log10(a0)
      - 10.0 * np.log10(1.0 + (f / f_1) ** 2)
      - 10.0 * np.log10(1.0 + (f / f_2) ** 2)
  )


pip_orth = FitPipeline(
    model=modello_bode_2poli_ortogonale,
    param_names=["A0", "f_0", "r"],
    p0=[a0_p0, 12.7e3, 1.8],
    limits={"A0": a0_lim, "f_0": (500.0, 200e3), "r": (1.0, 20.0)},
    run_minos=True,
    verbose=True,
)
res_orth = pip_orth.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_cas)

A0_d = float(res_orth["A0"].valore)
A0_d_cas = float(res_orth["A0"].err_hesse)
f0_d = float(res_orth["f_0"].valore)
f0_d_cas = float(res_orth["f_0"].err_hesse)
r_d = float(res_orth["r"].valore)
r_d_cas = float(res_orth["r"].err_hesse)

f1_d = f0_d / np.sqrt(r_d)
f2_d = f0_d * np.sqrt(r_d)
f3db_d = calcola_f3db_2poli(f1_d, f2_d)
f1_d_cas, f2_d_cas, f3db_d_cas = propaga_f1_f2_da_ortogonale_cas(
    f0_d, r_d, get_sub_cov(res_orth, ["f_0", "r"])
)
rho_f0_r = get_corr_by_names(res_orth, "f_0", "r")

# ==============================================================================
# MONTE CARLO SISTEMATICO UNIFICATO (PORTATA V/div ±3.2% SU TUTTI E 4 I MODELLI)
# ==============================================================================
rng = np.random.default_rng(42)
n_mc = 3000
delta_max = 0.032
scale_in_uniche = np.unique(vdiv_in_fit)
scale_out_uniche = np.unique(vdiv_out_fit)

pip_mc_a = FitPipeline(
    model=modello_bode_2poli_deg,
    param_names=["A0", "f_p"],
    p0=[A0_a, fp_a],
    limits={"A0": a0_lim, "f_p": (500.0, 200e3)},
    run_minos=False,
    verbose=False,
)
pip_mc_b = FitPipeline(
    model=modello_bode_2poli_dist,
    param_names=["A0", "f_1", "f_2"],
    p0=[A0_b, f1_b, f2_b],
    limits={"A0": a0_lim, "f_1": (500.0, 200e3), "f_2": (500.0, 500e3)},
    run_minos=False,
    verbose=False,
)
pip_mc_c = FitPipeline(
    model=modello_bode_2poli_dist,
    param_names=["A0", "f_1", "f_2"],
    p0=[A0_fix_val, f1_c, f2_c],
    limits={"f_1": (500.0, 200e3), "f_2": (500.0, 500e3)},
    fixed={"A0": True},
    run_minos=False,
    verbose=False,
)
pip_mc_d = FitPipeline(
    model=modello_bode_2poli_ortogonale,
    param_names=["A0", "f_0", "r"],
    p0=[A0_d, f0_d, r_d],
    limits={"A0": a0_lim, "f_0": (500.0, 200e3), "r": (1.0, 20.0)},
    run_minos=False,
    verbose=False,
)

# Array risultati MC
A0_mc_a, fp_mc_a = np.empty(n_mc), np.empty(n_mc)
A0_mc_b, f1_mc_b, f2_mc_b, f3db_mc_b = (
    np.empty(n_mc),
    np.empty(n_mc),
    np.empty(n_mc),
    np.empty(n_mc),
)
A0_mc_c, f1_mc_c, f2_mc_c, f3db_mc_c = (
    np.empty(n_mc),
    np.empty(n_mc),
    np.empty(n_mc),
    np.empty(n_mc),
)
A0_mc_d, f0_mc_d, r_mc_d, f1_mc_d, f2_mc_d, f3db_mc_d = (
    np.empty(n_mc),
    np.empty(n_mc),
    np.empty(n_mc),
    np.empty(n_mc),
    np.empty(n_mc),
    np.empty(n_mc),
)

with warnings.catch_warnings():
  warnings.simplefilter("ignore", RuntimeWarning)
  for i in range(n_mc):
    vin_pert = vin_fit.copy()
    vout_pert = vout_fit.copy()
    for s in scale_in_uniche:
      vin_pert[vdiv_in_fit == s] *= 1.0 + rng.uniform(-delta_max, delta_max)
    for s in scale_out_uniche:
      vout_pert[vdiv_out_fit == s] *= 1.0 + rng.uniform(-delta_max, delta_max)

    H_pert = vout_pert / vin_pert
    G_db_pert = 20.0 * np.log10(H_pert)

    # [A]
    ra = pip_mc_a.fit(f_fit, G_db_pert, err_x=err_f, err_y=err_G_db_cas)
    A0_mc_a[i] = ra["A0"].valore
    fp_mc_a[i] = ra["f_p"].valore

    # [B]
    rb = pip_mc_b.fit(f_fit, G_db_pert, err_x=err_f, err_y=err_G_db_cas)
    A0_mc_b[i] = rb["A0"].valore
    f1_i, f2_i = float(rb["f_1"].valore), float(rb["f_2"].valore)
    f1_mc_b[i], f2_mc_b[i] = min(f1_i, f2_i), max(f1_i, f2_i)
    f3db_mc_b[i] = calcola_f3db_2poli(f1_mc_b[i], f2_mc_b[i])

    # [C] (se a0_fixed is None, anche A0_plateau viene ricalcolato sulle tracce perturbate)
    if cfg["a0_fixed"] is None:
      a0_fix_i = (
          float(np.mean(H_pert[mask_plat]))
          if np.any(mask_plat)
          else float(H_pert[0])
      )
      pip_mc_c._p0[0] = a0_fix_i
    else:
      a0_fix_i = A0_fix_val
    A0_mc_c[i] = a0_fix_i
    rc = pip_mc_c.fit(f_fit, G_db_pert, err_x=err_f, err_y=err_G_db_cas)
    f1_ci, f2_ci = float(rc["f_1"].valore), float(rc["f_2"].valore)
    f1_mc_c[i], f2_mc_c[i] = min(f1_ci, f2_ci), max(f1_ci, f2_ci)
    f3db_mc_c[i] = calcola_f3db_2poli(f1_mc_c[i], f2_mc_c[i])

    # [D]
    rd = pip_mc_d.fit(f_fit, G_db_pert, err_x=err_f, err_y=err_G_db_cas)
    A0_mc_d[i] = rd["A0"].valore
    f0_di, r_di = float(rd["f_0"].valore), float(rd["r"].valore)
    f0_mc_d[i], r_mc_d[i] = f0_di, r_di
    f1_mc_d[i] = f0_di / np.sqrt(r_di)
    f2_mc_d[i] = f0_di * np.sqrt(r_di)
    f3db_mc_d[i] = calcola_f3db_2poli(f1_mc_d[i], f2_mc_d[i])

# Deviazioni standard sistematiche MC
A0_a_sis = float(np.std(A0_mc_a, ddof=1))
fp_a_sis = float(np.std(fp_mc_a, ddof=1))
f3db_a_sis = fp_a_sis * k_3db_2p

A0_b_sis = float(np.std(A0_mc_b, ddof=1))
f1_b_sis = float(np.std(f1_mc_b, ddof=1))
f2_b_sis = float(np.std(f2_mc_b, ddof=1))
f3db_b_sis = float(np.std(f3db_mc_b, ddof=1))

A0_c_sis = float(np.std(A0_mc_c, ddof=1))
f1_c_sis = float(np.std(f1_mc_c, ddof=1))
f2_c_sis = float(np.std(f2_mc_c, ddof=1))
f3db_c_sis = float(np.std(f3db_mc_c, ddof=1))

A0_d_sis = float(np.std(A0_mc_d, ddof=1))
f0_d_sis = float(np.std(f0_mc_d, ddof=1))
r_d_sis = float(np.std(r_mc_d, ddof=1))
f1_d_sis = float(np.std(f1_mc_d, ddof=1))
f2_d_sis = float(np.std(f2_mc_d, ddof=1))
f3db_d_sis = float(np.std(f3db_mc_d, ddof=1))


def fmt_par_khz(val: float, cas: float, sis: float) -> str:
  tot = np.sqrt(cas**2 + sis**2)
  return (
      f"{val/1e3:.2f} +/- {cas/1e3:.2f} (cas) +/- {sis/1e3:.2f} (sis) "
      f"[tot: +/- {tot/1e3:.2f}] kHz"
  )


# ==============================================================================
# RIEPILOGO COMPLETO (CASUALE + SISTEMATICO MC + TOTALE)
# ==============================================================================
print(
    "\n==========================================================================="
)
print(f"RIEPILOGO BODE CATENA COMPLETA [{cfg['tag'].upper()}] (MC N={n_mc})")
print(
    "==========================================================================="
)
print(
    f"Valori teorici nominali: A0 = {A0_teor:.2f} ({20*np.log10(A0_teor):.2f} dB) | "
    f"f_p = {fp_teor/1e3:.2f} kHz | f_-3dB = {f3db_teor/1e3:.2f} kHz"
)
print(f"Taglio -3 dB sperimentale (tabella): {f3db_exp_tab/1e3:.2f} kHz")

print(
    f"\n[A] Modello a 2 poli coincidenti (A0, f_p) — chi2/dof = {res_2p.chi2_rid:.3f}:"
)
print(
    f"    A0     = {A0_a:.3f} +/- {A0_a_cas:.3f} (cas) +/- {A0_a_sis:.3f} (sis) "
    f"[tot: +/- {np.sqrt(A0_a_cas**2 + A0_a_sis**2):.3f}] [{20*np.log10(A0_a):.2f} dB]"
)
print(f"    f_p    = {fmt_par_khz(fp_a, fp_a_cas, fp_a_sis)}")
print(f"    f_-3dB = {fmt_par_khz(f3db_a, f3db_a_cas, f3db_a_sis)}")

print(
    f"\n[B] Modello a 2 poli distinti (A0, f_1, f_2) — chi2/dof = {res_3p.chi2_rid:.3f}:"
)
print(
    f"    A0     = {A0_b:.3f} +/- {A0_b_cas:.3f} (cas) +/- {A0_b_sis:.3f} (sis) "
    f"[tot: +/- {np.sqrt(A0_b_cas**2 + A0_b_sis**2):.3f}] [{20*np.log10(A0_b):.2f} dB]"
)
print(f"    f_1    = {fmt_par_khz(f1_b, f1_b_cas, f1_b_sis)}")
print(f"    f_2    = {fmt_par_khz(f2_b, f2_b_cas, f2_b_sis)}")
print(f"    f_-3dB = {fmt_par_khz(f3db_b, f3db_b_cas, f3db_b_sis)}")
print(f"    corr(f_1, f_2) = {rho_f1_f2:+.3f}")

print(
    f"\n[C] Modello a 2 poli distinti con A0 fissato = {A0_fix_val:.3f} ({20*np.log10(A0_fix_val):.2f} dB) — chi2/dof = {res_fix_a0.chi2_rid:.3f}:"
)
if cfg["a0_fixed"] is None:
  print(f"    A0_plat= {A0_fix_val:.3f} +/- {A0_c_sis:.3f} (sis plateau MC)")
print(f"    f_1    = {fmt_par_khz(f1_c, f1_c_cas, f1_c_sis)}")
print(f"    f_2    = {fmt_par_khz(f2_c, f2_c_cas, f2_c_sis)}")
print(f"    f_-3dB = {fmt_par_khz(f3db_c, f3db_c_cas, f3db_c_sis)}")
print(f"    corr(f_1, f_2) = {rho_c_f1_f2:+.3f}")

print(
    f"\n[D] Modello riparametrizzato (A0, f_0 = sqrt(f1*f2), r = f2/f1) — chi2/dof = {res_orth.chi2_rid:.3f}:"
)
print(
    f"    A0     = {A0_d:.3f} +/- {A0_d_cas:.3f} (cas) +/- {A0_d_sis:.3f} (sis) "
    f"[tot: +/- {np.sqrt(A0_d_cas**2 + A0_d_sis**2):.3f}] [{20*np.log10(A0_d):.2f} dB]"
)
print(f"    f_0    = {fmt_par_khz(f0_d, f0_d_cas, f0_d_sis)}")
print(
    f"    r      = {r_d:.3f} +/- {r_d_cas:.3f} (cas) +/- {r_d_sis:.3f} (sis) "
    f"[tot: +/- {np.sqrt(r_d_cas**2 + r_d_sis**2):.3f}]"
)
print(f"    f_1    = {fmt_par_khz(f1_d, f1_d_cas, f1_d_sis)}")
print(f"    f_2    = {fmt_par_khz(f2_d, f2_d_cas, f2_d_sis)}")
print(f"    f_-3dB = {fmt_par_khz(f3db_d, f3db_d_cas, f3db_d_sis)}")
print(f"    corr(f_0, r) = {rho_f0_r:+.3f}")
print(
    "==========================================================================="
)