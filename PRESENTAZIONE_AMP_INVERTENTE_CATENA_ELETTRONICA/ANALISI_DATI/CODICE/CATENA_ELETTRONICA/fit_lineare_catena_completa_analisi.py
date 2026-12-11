from __future__ import annotations

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from LabPhysicsTools import FitPipeline
from metrologia_catena import sigma_lsb_from_scale, stima_rumore_ch2, DEFAULT_NOISE_DIR

# ================= SWITCH CON / SENZA BIAS =================
USE_BIAS = True  # False -> catena senza bias | True -> catena con bias

SIM_ROOT = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "ANALISI_DATI/SIMULAZIONI"
)

CONFIG_LIN_ANALISI = {
    False: {
        "tag": "no_bias",
        "csv_path": (
            SIM_ROOT
            / "sim_catena_no_bias_linearita"
            / "risultati_sim_catena_no_bias_linearita.csv"
        ),
        "m_atteso": 0.01896,
        "sigma_m_atteso": 0.00007,
        "t_max_fit_us": 10.5,
    },
    True: {
        "tag": "bias",
        "csv_path": (
            SIM_ROOT
            / "sim_catena_bias_linearita"
            / "risultati_sim_catena_bias_linearita.csv"
        ),
        "m_atteso": 0.01201,
        "sigma_m_atteso": 0.00005,
        "t_max_fit_us": 10.5,
    },
}

cfg = CONFIG_LIN_ANALISI[USE_BIAS]
mode_tag = str(cfg["tag"])
# ===========================================================

df = pd.read_csv(Path(cfg["csv_path"]))

# Sensibilità teorica/simulata attesa [V/pC]
m_atteso = float(cfg["m_atteso"])
sigma_m_atteso = float(cfg["sigma_m_atteso"])

x_all = df["Qin_pC"].to_numpy(dtype=float)
y_all = df["Vout_exp_V"].to_numpy(dtype=float)
vdiv_all = df["Vdiv_V"].to_numpy(dtype=float)
err_y_all = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_all

# Filtro opzionale sulla regione lineare (es. T <= 12.5 us); se non serve, imposta t_max_fit_us = np.inf
t_max_fit_us = float(cfg["t_max_fit_us"])
if "T_us" in df.columns and np.isfinite(t_max_fit_us):
  mask_fit = df["T_us"].to_numpy(dtype=float) <= t_max_fit_us
else:
  mask_fit = np.ones(len(df), dtype=bool)

x_lin = x_all[mask_fit]
y_lin = y_all[mask_fit]
vdiv_out_lin = vdiv_all[mask_fit]

# Incertezza statistica di lettura/quantizzazione su Vout (0.1 div, distribuzione uniforme)
err_x = np.zeros_like(x_lin)
"""
if USE_BIAS==False:
    err_y = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_out_lin
else:
    err_y_lsb = sigma_lsb_from_scale(vdiv_out_lin)
    print(f"Err_y_lsb: {err_y_lsb}")
    sigma_noise_val, _ = stima_rumore_ch2(noise_dir=DEFAULT_NOISE_DIR)
    err_y_noise = np.full_like(vdiv_out_lin, float(sigma_noise_val), dtype=float)
    print(f"Err_y_noise: {err_y_noise}")
    err_y = np.sqrt(2*err_y_lsb**2 + 2*err_y_noise**2)

print(f"Err y: {err_y}")
"""
err_y = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_out_lin

def retta_linearita(q_in: np.ndarray, m: float, q: float) -> np.ndarray:
  return m * q_in + q


pip_lin = FitPipeline(
    model=retta_linearita,
    param_names=["m", "q"],
    p0=[m_atteso, 0.0],
    run_minos=True,
    verbose=True,
)

res_lin = pip_lin.fit(x_lin, y_lin, err_x=err_x, err_y=err_y, odr_lin_Newton=True)

m_val = float(res_lin["m"].valore)
m_err = float(res_lin["m"].err_hesse)
q_val = float(res_lin["q"].valore)
q_err = float(res_lin["q"].err_hesse)

# Propagazione conservativa dell'incertezza sistematica di scala (±3.2% su Vout)
delta_max = 0.032
sigma_m_sist_analitica = m_val * (delta_max / np.sqrt(3.0))
sigma_q_sist_analitica = abs(q_val) * (delta_max / np.sqrt(3.0))

print(f"\n=== ANALISI LINEARITÀ [{mode_tag.upper()}] (N={len(x_lin)}/{len(x_all)}) ===")
print(
    f"m = {m_val:.6f} +/- {m_err:.6f} V/pC (stat, Hesse) "
    f"+/- {sigma_m_sist_analitica:.6f} V/pC (sist)"
)
print(
    f"q = {q_val:.5f} +/- {q_err:.5f} V (stat, Hesse) "
    f"+/- {sigma_q_sist_analitica:.5f} V (sist)"
)
if res_lin["m"].minos_ok:
  print(
      f"MINOS m: +{res_lin['m'].err_minos_up:.6f} /"
      f" -{res_lin['m'].err_minos_down:.6f}"
  )

# ==================== MONTE CARLO PER PORTATA V/div ====================
rng = np.random.default_rng(42)
n_mc = 2000
scale_out_uniche = np.unique(vdiv_out_lin)

m_mc = np.empty(n_mc)
q_mc = np.empty(n_mc)

pip_mc = FitPipeline(
    model=retta_linearita,
    param_names=["m", "q"],
    p0=[m_val, q_val],
    run_minos=False,
    verbose=False,
)

with warnings.catch_warnings():
  warnings.simplefilter("ignore", RuntimeWarning)
  for i in range(n_mc):
    y_pert = y_lin.copy()
    for s in scale_out_uniche:
      y_pert[vdiv_out_lin == s] *= 1.0 + rng.uniform(-delta_max, delta_max)

    res_i = pip_mc.fit(
        x_lin, y_pert, err_x=err_x, err_y=err_y, odr_lin_Newton=True
    )
    m_mc[i] = res_i["m"].valore
    q_mc[i] = res_i["q"].valore

sigma_m_sist = float(np.std(m_mc, ddof=1))
sigma_q_sist = float(np.std(q_mc, ddof=1))

print(
    f"\nAnalitica -> sigma_sist(m) = {sigma_m_sist_analitica:.6f} V/pC, "
    f"sigma_sist(q) = {sigma_q_sist_analitica:.5f} V"
)
print(
    f"MC (N={n_mc}) -> sigma_sist(m) = {sigma_m_sist:.6f} V/pC, "
    f"sigma_sist(q) = {sigma_q_sist:.5f} V"
)

t_m = np.abs(m_val - m_atteso) / np.sqrt(
    sigma_m_sist**2 + m_err**2 + sigma_m_atteso**2
)
t_q = np.abs(q_val) / np.sqrt(sigma_q_sist**2 + q_err**2)
print(f"t_m = {t_m:.4f}")
print(f"t_q = {t_q:.4f}")