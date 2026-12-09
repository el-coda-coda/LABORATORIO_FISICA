from __future__ import annotations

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
# mask_valid = freq <= 400e3

f_fit = freq[mask_valid]
vin_fit = vin[mask_valid]
vout_fit = vout[mask_valid]
vdiv_in_fit = vdiv_in[mask_valid]
vdiv_out_fit = vdiv_out[mask_valid]

# 2. Guadagno sperimentale |H| = Vout / Vin, modulo in dB ed errore combinato (lettura + scala)
H_exp = vout_fit / vin_fit
G_db_exp = 20.0 * np.log10(H_exp)

delta_max = 0.032
sigma_scala_rel = delta_max / np.sqrt(3.0)

err_vin_lett = (0.1 * vdiv_in_fit) / np.sqrt(3.0)
err_vout_lett = (0.1 * vdiv_out_fit) / np.sqrt(3.0)

rel_vin_tot2 = (err_vin_lett / vin_fit) ** 2 + sigma_scala_rel**2
rel_vout_tot2 = (err_vout_lett / vout_fit) ** 2 + sigma_scala_rel**2

err_H_tot = H_exp * np.sqrt(rel_vin_tot2 + rel_vout_tot2)
err_G_db_tot = (20.0 / np.log(10.0)) * (err_H_tot / H_exp)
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


def propaga_f3db_2poli(
    f1: float, f2: float, cov_f1_f2: np.ndarray
) -> float:
  """Propaga l'incertezza su f_-3dB da (f1, f2) includendo la covarianza."""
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


def propaga_f1_f2_da_ortogonale(
    f0: float, r: float, cov_f0_r: np.ndarray
) -> tuple[float, float, float]:
  """Propaga errori su f1, f2 e f_-3dB da (f0, r) includendo cov(f0, r)."""
  sqrt_r = np.sqrt(r)
  g1 = np.array([1.0 / sqrt_r, -0.5 * f0 / (r * sqrt_r)], dtype=float)
  g2 = np.array([sqrt_r, 0.5 * f0 / sqrt_r], dtype=float)

  J = np.vstack([g1, g2])
  cov_f1_f2 = J @ cov_f0_r @ J.T
  f1_err = float(np.sqrt(max(cov_f1_f2[0, 0], 0.0)))
  f2_err = float(np.sqrt(max(cov_f1_f2[1, 1], 0.0)))
  f3db_err = propaga_f3db_2poli(f0 / sqrt_r, f0 * sqrt_r, cov_f1_f2)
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
res_2p = pip_2p.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_tot)

A0_a = float(res_2p["A0"].valore)
A0_a_err = float(res_2p["A0"].err_hesse)
fp_a = float(res_2p["f_p"].valore)
fp_a_err = float(res_2p["f_p"].err_hesse)

k_3db_2p = np.sqrt(np.sqrt(2.0) - 1.0)
f3db_a = fp_a * k_3db_2p
f3db_a_err = fp_a_err * k_3db_2p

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
res_3p = pip_3p.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_tot)

A0_b = float(res_3p["A0"].valore)
A0_b_err = float(res_3p["A0"].err_hesse)
f1_b = float(res_3p["f_1"].valore)
f1_b_err = float(res_3p["f_1"].err_hesse)
f2_b = float(res_3p["f_2"].valore)
f2_b_err = float(res_3p["f_2"].err_hesse)
f3db_b = calcola_f3db_2poli(f1_b, f2_b)
f3db_b_err = propaga_f3db_2poli(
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
res_fix_a0 = pip_fix_a0.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_tot)

f1_c = float(res_fix_a0["f_1"].valore)
f1_c_err = float(res_fix_a0["f_1"].err_hesse)
f2_c = float(res_fix_a0["f_2"].valore)
f2_c_err = float(res_fix_a0["f_2"].err_hesse)
f3db_c = calcola_f3db_2poli(f1_c, f2_c)
f3db_c_err = propaga_f3db_2poli(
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
res_orth = pip_orth.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_tot)

A0_d = float(res_orth["A0"].valore)
A0_d_err = float(res_orth["A0"].err_hesse)
f0_d = float(res_orth["f_0"].valore)
f0_d_err = float(res_orth["f_0"].err_hesse)
r_d = float(res_orth["r"].valore)
r_d_err = float(res_orth["r"].err_hesse)

f1_d = f0_d / np.sqrt(r_d)
f2_d = f0_d * np.sqrt(r_d)
f3db_d = calcola_f3db_2poli(f1_d, f2_d)
f1_d_err, f2_d_err, f3db_d_err = propaga_f1_f2_da_ortogonale(
    f0_d, r_d, get_sub_cov(res_orth, ["f_0", "r"])
)
rho_f0_r = get_corr_by_names(res_orth, "f_0", "r")

# ==============================================================================
# RIEPILOGO
# ==============================================================================
print(
    "\n==========================================================================="
)
print(f"RIEPILOGO BODE CATENA COMPLETA [{cfg['tag'].upper()}] (ERRORE LETTURA + SCALA)")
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
    f"    A0     = {A0_a:.3f} +/- {A0_a_err:.3f} [{20*np.log10(A0_a):.2f} dB]"
)
print(f"    f_p    = {fp_a/1e3:.2f} +/- {fp_a_err/1e3:.2f} kHz")
print(f"    f_-3dB = {f3db_a/1e3:.2f} +/- {f3db_a_err/1e3:.2f} kHz")

print(
    f"\n[B] Modello a 2 poli distinti (A0, f_1, f_2) — chi2/dof = {res_3p.chi2_rid:.3f}:"
)
print(
    f"    A0     = {A0_b:.3f} +/- {A0_b_err:.3f} [{20*np.log10(A0_b):.2f} dB]"
)
print(f"    f_1    = {f1_b/1e3:.2f} +/- {f1_b_err/1e3:.2f} kHz")
print(f"    f_2    = {f2_b/1e3:.2f} +/- {f2_b_err/1e3:.2f} kHz")
print(f"    f_-3dB = {f3db_b/1e3:.2f} +/- {f3db_b_err/1e3:.2f} kHz")
print(f"    corr(f_1, f_2) = {rho_f1_f2:+.3f}")

print(
    f"\n[C] Modello a 2 poli distinti con A0 fissato = {A0_fix_val:.3f} ({20*np.log10(A0_fix_val):.2f} dB) — chi2/dof = {res_fix_a0.chi2_rid:.3f}:"
)
print(f"    f_1    = {f1_c/1e3:.2f} +/- {f1_c_err/1e3:.2f} kHz")
print(f"    f_2    = {f2_c/1e3:.2f} +/- {f2_c_err/1e3:.2f} kHz")
print(f"    f_-3dB = {f3db_c/1e3:.2f} +/- {f3db_c_err/1e3:.2f} kHz")
print(f"    corr(f_1, f_2) = {rho_c_f1_f2:+.3f}")

print(
    f"\n[D] Modello riparametrizzato (A0, f_0 = sqrt(f1*f2), r = f2/f1) — chi2/dof = {res_orth.chi2_rid:.3f}:"
)
print(
    f"    A0     = {A0_d:.3f} +/- {A0_d_err:.3f} [{20*np.log10(A0_d):.2f} dB]"
)
print(f"    f_0    = {f0_d/1e3:.2f} +/- {f0_d_err/1e3:.2f} kHz")
print(f"    r      = {r_d:.3f} +/- {r_d_err:.3f}")
print(f"    f_1    = {f1_d/1e3:.2f} +/- {f1_d_err/1e3:.2f} kHz")
print(f"    f_2    = {f2_d/1e3:.2f} +/- {f2_d_err/1e3:.2f} kHz")
print(f"    f_-3dB = {f3db_d/1e3:.2f} +/- {f3db_d_err/1e3:.2f} kHz")
print(f"    corr(f_0, r) = {rho_f0_r:+.3f}")
print(
    "==========================================================================="
)