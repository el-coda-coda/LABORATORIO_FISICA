import numpy as np
import pandas as pd
from LabPhysicsTools import FitPipeline

df = pd.read_csv("/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/ANALISI_DATI/SIMULAZIONI/sim_amp_inv_vtc/risultati_sim_amp_inv_vtc.csv")

A = -4.48023
sigma_A = 0.00141378

def parse_vdiv(val: str) -> float:
    s = str(val).strip()
    return float(s[:-2]) * 1e-3 if s.endswith("mV") else float(s[:-1])

vdiv_in = df["vdiv_in"].apply(parse_vdiv).to_numpy()
vdiv_out = df["vdiv_out"].apply(parse_vdiv).to_numpy()

# Filtro zona lineare (esclusi vtc_11, vtc_12, vtc_13, vtc_14 in saturazione)
mask_lin = ~df["caso"].isin(["vtc_05","vtc_12", "vtc_13", "vtc_14"]).to_numpy()

x_lin = df["vin_pp_exp"].to_numpy()[mask_lin]
y_lin = df["vout_pp_exp"].to_numpy()[mask_lin]

# Incertezza di quantizzazione Vpp (0.1 div, fattore sqrt(2/3))
err_x = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_in[mask_lin]
err_y = np.sqrt(1.0 / 3.0) * 0.1 * vdiv_out[mask_lin]

def retta_vtc(x, m, q):
    return m * x + q

pip_vtc = FitPipeline(
    model=retta_vtc,
    param_names=["m", "q"],
    p0=[4.48, 0.0],
    run_minos=True,
    verbose=True,
)

res_vtc = pip_vtc.fit(x_lin, y_lin, err_x=err_x, err_y=err_y, odr_lin_Newton=True)

# Propagazione conservativa dell'incertezza sistematica di scala (±3.2% per canale)
m_val = res_vtc["m"].valore
m_err = res_vtc["m"].err_hesse
q_val = res_vtc["q"].valore
q_err = res_vtc["q"].err_hesse
sigma_m_sist = m_val * np.sqrt(2.0) * (0.032 / np.sqrt(3.0))
sigma_q_sist = q_val * (0.032 / np.sqrt(3.0))

print(f"m = {m_val:.4f} +/- {m_err:.4f} (stat, Hesse) +/- {sigma_m_sist:.4f} (sist)")
print(f"q = {q_val:.4f} +/- {q_err:.4f} (stat, Hesse) +/- {sigma_q_sist:.4f} (sist)")
if res_vtc["m"].minos_ok:
    print(f"MINOS m: +{res_vtc['m'].err_minos_up:.4f} / -{res_vtc['m'].err_minos_down:.4f}")
    
# ==================== ANALISI SATURAZIONE ====================
mask_sat = ~mask_lin
y_sat = df["vout_pp_exp"].to_numpy()[mask_sat]
vdiv_out_sat = vdiv_out[mask_sat]

n_sat = len(y_sat)
v_sat_mean = float(np.mean(y_sat))
v_sat_std = float(np.std(y_sat, ddof=1))              # deviazione standard campionaria (N - 1)
v_sat_sem = float(v_sat_std / np.sqrt(n_sat))        # errore standard della media (s / sqrt(N))

# Contributo sistematico di scala (±3.2% uniforme -> / sqrt(3))
v_sat_sist = float(v_sat_mean * (0.032 / np.sqrt(3.0)))

print(f"\n=== Saturazione (N = {n_sat}) ===")
print(f"Valori V_out,pp : {y_sat}")
print(f"V_sat media      = {v_sat_mean:.4f} V")
print(f"Dev. std camp. s = {v_sat_std:.4f} V")
print(f"Err. std media   = {v_sat_sem:.4f} V  (± {v_sat_sist:.4f} V sist)")
# ===============================================================

#analisi di montecarlo

vdiv_in_lin = vdiv_in[mask_lin]
vdiv_out_lin = vdiv_out[mask_lin]

# Assumendo x_lin, y_lin, vdiv_in_lin, vdiv_out_lin già definiti
rng = np.random.default_rng(42)
n_mc = 20000
delta_max = 0.032  # ±3.2% (TBS1000B + sonde 10X)

# 1. Stima analitica conservativa su m
sigma_m_sist_analitica = m_val * np.sqrt(2.0) * (delta_max / np.sqrt(3.0))
sigma_q_sist_analitica = q_val * (delta_max / np.sqrt(3.0))

# 2. Stima Monte Carlo per portata V/div (propaga sia su m sia su q)
scale_in_uniche = np.unique(vdiv_in_lin)
scale_out_uniche = np.unique(vdiv_out_lin)
pesi = 1.0 / (err_y**2 + (m_val * err_x)**2)

pip_mc = FitPipeline(
    model=retta_vtc,
    param_names=["m", "q"],
    p0=[m_val, q_val],
    run_minos=False,
    verbose=False,
)

rng = np.random.default_rng(42)
delta_max = 0.032  # ±3.2% (TBS1000B + sonde 10X)

scale_in_uniche = np.unique(vdiv_in_lin)
scale_out_uniche = np.unique(vdiv_out_lin)

m_mc = np.empty(n_mc)
q_mc = np.empty(n_mc)

import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for i in range(n_mc):
        x_pert = x_lin.copy()
        y_pert = y_lin.copy()

        # Perturbazione indipendente per ciascuna portata del canale 1 (ingresso)
        for s in scale_in_uniche:
            x_pert[vdiv_in_lin == s] *= 1.0 + rng.uniform(-delta_max, delta_max)

        # Perturbazione indipendente per ciascuna portata del canale 2 (uscita)
        for s in scale_out_uniche:
            y_pert[vdiv_out_lin == s] *= 1.0 + rng.uniform(-delta_max, delta_max)

        res_i = pip_mc.fit(x_pert, y_pert, err_x=err_x, err_y=err_y, odr_lin_Newton=True)
        m_mc[i] = res_i["m"].valore
        q_mc[i] = res_i["q"].valore

sigma_m_sist = np.std(m_mc, ddof=1)
sigma_q_sist = np.std(q_mc, ddof=1)
print(f"Analitica -> sigma_sist(m) = {sigma_m_sist_analitica:.4f}, sigma_sist(q) = {sigma_q_sist_analitica:.4f} V")
print(f"MC con FitPipeline (N={n_mc}) -> sigma_sist(m) = {sigma_m_sist:.4f}, sigma_sist(q) = {sigma_q_sist:.4f} V")

t_m = np.abs(-m_val - A) / np.sqrt(sigma_m_sist**2 + m_err**2 + sigma_A**2)
t_q = np.abs(q_val) / np.sqrt(sigma_q_sist**2 + q_err**2)
print(f"t_m = {t_m:.4f}")
print(f"t_q = {t_q:.4f}")