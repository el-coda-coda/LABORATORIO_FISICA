import warnings
import numpy as np
import pandas as pd
from LabPhysicsTools import FitPipeline

# 1. Caricamento dati sperimentali risposta in frequenza
df = pd.read_csv(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/ANALISI_DATI/SIMULAZIONI/sim_amp_inv_freq/risultati_sim_amp_inv_freq.csv"
)

# Valori teorici attesi e parametri ereditati dalla VTC
A0_teor = 4.48023
sigma_A0_teor = 0.00141378
Gn_teor = 1.0 + A0_teor
GBW_teor = 2.62e6
fH_teor = 478e3
sigma_fH_teor_cas = 14.8248e3
sigma_fH_teor_sis = 30.2809e3

A0_vtc = 4.4744
sigma_A0_vtc_stat = 0.0270
sigma_A0_vtc_sist = 0.0821
sigma_A0_vtc_tot = np.sqrt(sigma_A0_vtc_stat**2 + sigma_A0_vtc_sist**2)

vpp_in_exp = 1.02
vdiv_in_exp = 0.2

def parse_vdiv(val: str) -> float:
    s = str(val).strip()
    return float(s[:-2]) * 1e-3 if s.endswith("mV") else float(s[:-1])

# Estrazione array
freq = df["freq_hz"].to_numpy(dtype=float)
vout = df["vpp_out_exp"].to_numpy(dtype=float)
vdiv_out = df["v_div"].apply(parse_vdiv).to_numpy()
vdiv_in = np.ones_like(freq) * vdiv_in_exp
vin = np.ones_like(freq) * vpp_in_exp

mask_valid = np.ones(len(freq), dtype=bool)
# mask_valid = freq <= 2.0e6

f_fit = freq[mask_valid]
vin_fit = vin[mask_valid]
vout_fit = vout[mask_valid]
vdiv_in_fit = vdiv_in[mask_valid]
vdiv_out_fit = vdiv_out[mask_valid]

# 2. Calcolo guadagno sperimentale |H| = Vout / Vin e modulo in dB
H_exp = vout_fit / vin_fit
G_db_exp = 20.0 * np.log10(H_exp)

# Incertezze casuali (0.1 div / sqrt(3))
err_vin_cas = (0.1 * vdiv_in_fit) / np.sqrt(3.0)
err_vout_cas = (0.1 * vdiv_out_fit) / np.sqrt(3.0)

err_H_cas = H_exp * np.sqrt((err_vin_cas / vin_fit) ** 2 + (err_vout_cas / vout_fit) ** 2)
err_G_db_cas = (20.0 / np.log(10.0)) * (err_H_cas / H_exp)
err_f = df["err_freq"].to_numpy(dtype=float)[mask_valid] if "err_freq" in df.columns else None

rng = np.random.default_rng(42)
n_mc = 5000
delta_max = 0.032
scale_in_uniche = np.unique(vdiv_in_fit)
scale_out_uniche = np.unique(vdiv_out_fit)

# ==============================================================================
# MODELLO A: FIT A 2 PARAMETRI (A0 E f_H LIBERI)
# ==============================================================================
def modello_bode_2par(f, A0, f_H):
    return 20.0 * np.log10(A0) - 10.0 * np.log10(1.0 + (f / f_H) ** 2)

pip_2par = FitPipeline(
    model=modello_bode_2par,
    param_names=["A0", "f_H"],
    p0=[4.48, 478e3],
    limits={"A0": (1.0, 10.0), "f_H": (1.0e2, 1.0e7)},
    run_minos=True,
    verbose=True,
)
res_2par = pip_2par.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_cas)

A0_2p = res_2par["A0"].valore
A0_2p_cas = res_2par["A0"].err_hesse
fH_2p = res_2par["f_H"].valore
fH_2p_cas = res_2par["f_H"].err_hesse

pip_mc_2par = FitPipeline(
    model=modello_bode_2par,
    param_names=["A0", "f_H"],
    p0=[A0_2p, fH_2p],
    limits={"A0": (1.0, 10.0), "f_H": (1.0e2, 1.0e7)},
    run_minos=False,
    verbose=False,
)

A0_mc_2p = np.empty(n_mc)
fH_mc_2p = np.empty(n_mc)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for i in range(n_mc):
        vin_pert = vin_fit.copy()
        vout_pert = vout_fit.copy()
        for s in scale_in_uniche:
            vin_pert[vdiv_in_fit == s] *= 1.0 + rng.uniform(-delta_max, delta_max)
        for s in scale_out_uniche:
            vout_pert[vdiv_out_fit == s] *= 1.0 + rng.uniform(-delta_max, delta_max)

        G_db_pert = 20.0 * np.log10(vout_pert / vin_pert)
        res_i = pip_mc_2par.fit(f_fit, G_db_pert, err_x=err_f, err_y=err_G_db_cas)
        A0_mc_2p[i] = res_i["A0"].valore
        fH_mc_2p[i] = res_i["f_H"].valore

A0_2p_sis = np.std(A0_mc_2p, ddof=1)
fH_2p_sis = np.std(fH_mc_2p, ddof=1)

# ==============================================================================
# MODELLO B: FIT A 1 PARAMETRO (SOLO f_H LIBERO, A0 VINCOLATO DALLA VTC)
# ==============================================================================
def modello_bode_1par(f, f_H):
    return 20.0 * np.log10(A0_vtc) - 10.0 * np.log10(1.0 + (f / f_H) ** 2)

pip_1par = FitPipeline(
    model=modello_bode_1par,
    param_names=["f_H"],
    p0=[478e3],
    limits={"f_H": (1.0e2, 1.0e7)},
    run_minos=True,
    verbose=True,
)
res_1par = pip_1par.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_cas)

fH_1p = res_1par["f_H"].valore
fH_1p_cas = res_1par["f_H"].err_hesse

fH_mc_1p = np.empty(n_mc)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for i in range(n_mc):
        vin_pert = vin_fit.copy()
        vout_pert = vout_fit.copy()
        for s in scale_in_uniche:
            vin_pert[vdiv_in_fit == s] *= 1.0 + rng.uniform(-delta_max, delta_max)
        for s in scale_out_uniche:
            vout_pert[vdiv_out_fit == s] *= 1.0 + rng.uniform(-delta_max, delta_max)

        # Estrae anche A0_vtc secondo la sua incertezza totale
        A0_i = rng.normal(A0_vtc, sigma_A0_vtc_tot)
        G_db_pert = 20.0 * np.log10(vout_pert / vin_pert)

        pip_mc_1par_i = FitPipeline(
            model=lambda f, f_H, a=A0_i: 20.0 * np.log10(a) - 10.0 * np.log10(1.0 + (f / f_H) ** 2),
            param_names=["f_H"],
            p0=[fH_1p],
            limits={"f_H": (1.0e2, 1.0e7)},
            run_minos=False,
            verbose=False,
        )
        res_i = pip_mc_1par_i.fit(f_fit, G_db_pert, err_x=err_f, err_y=err_G_db_cas)
        fH_mc_1p[i] = res_i["f_H"].valore

fH_1p_sis = np.std(fH_mc_1p, ddof=1)

""" Il metodo 3 risulta non essere significativo, troppi pochi punti nella discesa per stimare la pendenza asintotica e l'intersezione con il guadagno a centro banda.
# ==============================================================================
# MODELLO C: FIT LINEARE ASINTOTICO LUNGO LA DISCESA (G_dB vs log10(f))
# ==============================================================================
f_min_discesa = 350e3  # <-- regola questa soglia in base ai tuoi punti
mask_disc = f_fit >= f_min_discesa

f_disc = f_fit[mask_disc]
vin_disc = vin_fit[mask_disc]
vout_disc = vout_fit[mask_disc]
vdiv_in_disc = vdiv_in_fit[mask_disc]
vdiv_out_disc = vdiv_out_fit[mask_disc]

log_f_disc = np.log10(f_disc)
G_disc = G_db_exp[mask_disc]
err_G_disc = err_G_db_cas[mask_disc]
err_vout_disc_cas = err_vout_cas[mask_disc]
err_vin_disc_cas = err_vin_cas[mask_disc]

G0_vtc = 20.0 * np.log10(A0_vtc)

def retta_asintoto(log_f, m_as, q_as):
    return m_as * log_f + q_as

pip_as = FitPipeline(
    model=retta_asintoto,
    param_names=["m_as", "q_as"],
    p0=[-20.0, G0_vtc + 20.0 * np.log10(478e3)],
    run_minos=True,
    verbose=True,
)
res_as = pip_as.fit(log_f_disc, G_disc, err_y=err_G_disc)

m_as = res_as["m_as"].valore
m_as_err = res_as["m_as"].err_hesse
q_as = res_as["q_as"].valore
q_as_err = res_as["q_as"].err_hesse

fH_as = 10.0 ** ((G0_vtc - q_as) / m_as)

pip_mc_as = FitPipeline(
    model=retta_asintoto,
    param_names=["m_as", "q_as"],
    p0=[m_as, q_as],
    run_minos=False,
    verbose=False,
)

scale_in_disc_uniche = np.unique(vdiv_in_disc)
scale_out_disc_uniche = np.unique(vdiv_out_disc)

# 1. Monte Carlo casuale: perturba V_in e V_out con le loro sigma_cas per stimare sigma_cas(fH_as)
fH_as_mc_cas = np.empty(n_mc)
# 2. Monte Carlo sistematico: perturba le portate V/div (±3.2%) e A0_vtc per stimare sigma_sis(fH_as)
m_as_mc_sis = np.empty(n_mc)
q_as_mc_sis = np.empty(n_mc)
fH_as_mc_sis = np.empty(n_mc)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for i in range(n_mc):
        # --- Propagazione casuale ---
        vin_c = vin_disc + rng.normal(0.0, err_vin_disc_cas)
        vout_c = vout_disc + rng.normal(0.0, err_vout_disc_cas)
        G_c = 20.0 * np.log10(vout_c / vin_c)
        res_c = pip_mc_as.fit(log_f_disc, G_c, err_y=err_G_disc)
        m_c = res_c["m_as"].valore
        q_c = res_c["q_as"].valore
        if np.abs(m_c) > 1e-6:
            fH_as_mc_cas[i] = 10.0 ** ((G0_vtc - q_c) / m_c)
        else:
            fH_as_mc_cas[i] = np.nan

        # --- Propagazione sistematica (scale V/div + A0_vtc) ---
        vin_s = vin_disc.copy()
        vout_s = vout_disc.copy()
        for s in scale_in_disc_uniche:
            vin_s[vdiv_in_disc == s] *= 1.0 + rng.uniform(-delta_max, delta_max)
        for s in scale_out_disc_uniche:
            vout_s[vdiv_out_disc == s] *= 1.0 + rng.uniform(-delta_max, delta_max)

        G_s = 20.0 * np.log10(vout_s / vin_s)
        res_s = pip_mc_as.fit(log_f_disc, G_s, err_y=err_G_disc)
        m_s = res_s["m_as"].valore
        q_s = res_s["q_as"].valore
        A0_s = rng.normal(A0_vtc, sigma_A0_vtc_tot)
        G0_s = 20.0 * np.log10(A0_s)

        m_as_mc_sis[i] = m_s
        q_as_mc_sis[i] = q_s
        if np.abs(m_s) > 1e-6:
            fH_as_mc_sis[i] = 10.0 ** ((G0_s - q_s) / m_s)
        else:
            fH_as_mc_sis[i] = np.nan

sigma_fH_as_cas = np.nanstd(fH_as_mc_cas, ddof=1)
sigma_fH_as_sis = np.nanstd(fH_as_mc_sis, ddof=1)
m_as_sis = np.nanstd(m_as_mc_sis, ddof=1)
q_as_sis = np.nanstd(q_as_mc_sis, ddof=1)

"""

# ==============================================================================
# 5. RIEPILOGO E CONFRONTO TRA I DUE MODELLI
# ==============================================================================
print("\n===========================================================================")
print("RIEPILOGO CONFRONTO FIT RISPOSTA IN FREQUENZA")
print("===========================================================================")

print(f"\n[1] Modello a 2 parametri (A0 e f_H liberi) — chi2/dof = {res_2par.chi2_rid:.3f}:")
print(f"    A0  = {A0_2p:.4f} +/- {A0_2p_cas:.4f} (cas) +/- {A0_2p_sis:.4f} (sis)")
print(f"    f_H = {fH_2p/1e3:.2f} +/- {fH_2p_cas/1e3:.2f} (cas) +/- {fH_2p_sis/1e3:.2f} (sis) kHz")
Gn_2p = 1.0 + A0_2p
GBW_2p = Gn_2p * fH_2p
s_GBW_2p = GBW_2p * np.sqrt(
    ((A0_2p_cas**2 + A0_2p_sis**2) / Gn_2p**2) + ((fH_2p_cas**2 + fH_2p_sis**2) / fH_2p**2)
)
t_fH_2p = np.abs(fH_2p - fH_teor) / np.sqrt(fH_2p_cas**2 + fH_2p_sis**2 + sigma_fH_teor_cas**2 + sigma_fH_teor_sis**2)
print(f"    GBW = {GBW_2p/1e6:.3f} +/- {s_GBW_2p/1e6:.3f} MHz | Compatibilita' f_H vs exp (sis): t = {t_fH_2p:.3f} sigma")
t_fH_2p_cas = np.abs(fH_2p - fH_teor) / np.sqrt(fH_2p_cas**2 + sigma_fH_teor_cas**2 )
print(f"Compatibilita' solo cas f_H vs exp: t = {t_fH_2p_cas:.3f} sigma")

print(f"\n[2] Modello a 1 parametro (solo f_H libero, A0 = {A0_vtc:.4f} da VTC) — chi2/dof = {res_1par.chi2_rid:.3f}:")
print(f"    f_H = {fH_1p/1e3:.2f} +/- {fH_1p_cas/1e3:.2f} (cas) +/- {fH_1p_sis/1e3:.2f} (sis) kHz")
Gn_1p = 1.0 + A0_vtc
GBW_1p = Gn_1p * fH_1p
s_GBW_1p = GBW_1p * np.sqrt(
    (sigma_A0_vtc_tot**2 / Gn_1p**2) + ((fH_1p_cas**2 + fH_1p_sis**2) / fH_1p**2)
)
t_fH_1p = np.abs(fH_1p - fH_teor) / np.sqrt(fH_1p_cas**2 + fH_1p_sis**2 + sigma_fH_teor_cas**2 + sigma_fH_teor_sis**2)
print(f"    GBW = {GBW_1p/1e6:.3f} +/- {s_GBW_1p/1e6:.3f} MHz | Compatibilita' f_H vs exp (sis): t = {t_fH_1p:.3f} sigma")
t_fH_1p_cas = np.abs(fH_1p - fH_teor) / np.sqrt(fH_1p_cas**2 + sigma_fH_teor_cas**2 )
print(f"Compatibilita' solo cas f_H vs exp: t = {t_fH_1p_cas:.3f} sigma")

""" Il metodo 3 risulta non essere significativo, troppi pochi punti nella discesa per stimare la pendenza asintotica e l'intersezione con il guadagno a centro banda.
t_fH_as = np.abs(fH_as - fH_teor) / np.sqrt(sigma_fH_as_cas**2 + sigma_fH_as_sis**2)
print(f"\n[3] Fit lineare asintotico (N = {np.sum(mask_disc)} punti con f >= {f_min_discesa/1e3:.0f} kHz) — chi2/dof = {res_as.chi2_rid:.3f}:")
print(f"    Pendenza m_as = {m_as:.2f} +/- {m_as_err:.2f} (cas) +/- {m_as_sis:.2f} (sis) dB/dec (atteso 1 polo: -20 dB/dec)")
print(f"    Intercetta q_as = {q_as:.2f} +/- {q_as_err:.2f} (cas) +/- {q_as_sis:.2f} (sis) dB")
print(f"    f_H (intersezione asintoti) = {fH_as/1e3:.2f} +/- {sigma_fH_as_cas/1e3:.2f} (cas) +/- {sigma_fH_as_sis/1e3:.2f} (sis) kHz | Compatibilita' vs teor: t = {t_fH_as:.3f} sigma")
"""