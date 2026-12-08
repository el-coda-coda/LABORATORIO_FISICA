import warnings
import numpy as np
import pandas as pd
from LabPhysicsTools import FitPipeline

# 1. Caricamento dati sperimentali risposta in frequenza
df = pd.read_csv(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/"
    "PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/"
    "ANALISI_DATI/SIMULAZIONI/sim_amp_inv_freq/risultati_sim_amp_inv_freq.csv"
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


def freq_3db_2poli(fp1: float | np.ndarray, fp2: float | np.ndarray):
  """Frequenza esatta a -3 dB di una cascata a 2 poli reali (1+(f/fp1)^2)(1+(f/fp2)^2) = 2."""
  s = fp1**2 + fp2**2
  p = (fp1**2) * (fp2**2)
  return np.sqrt(0.5 * (-s + np.sqrt(s**2 + 4.0 * p)))


# Estrazione array
freq = df["freq_hz"].to_numpy(dtype=float)
vout = df["vpp_out_exp"].to_numpy(dtype=float)
vdiv_out = df["v_div"].apply(parse_vdiv).to_numpy()
vdiv_in = np.ones_like(freq) * vdiv_in_exp
vin = np.ones_like(freq) * vpp_in_exp

mask_valid = np.ones(len(freq), dtype=bool)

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

err_H_cas = H_exp * np.sqrt(
    (err_vin_cas / vin_fit) ** 2 + (err_vout_cas / vout_fit) ** 2
)
err_G_db_cas = (20.0 / np.log(10.0)) * (err_H_cas / H_exp)
err_f = (
    df["err_freq"].to_numpy(dtype=float)[mask_valid]
    if "err_freq" in df.columns
    else None
)

rng = np.random.default_rng(42)
n_mc = 5000
delta_max = 0.032
scale_in_uniche = np.unique(vdiv_in_fit)
scale_out_uniche = np.unique(vdiv_out_fit)


# ==============================================================================
# MODELLO A: FIT A 3 PARAMETRI (A0, f_p1, f_p2 LIBERI)
# ==============================================================================
def modello_bode_2poli_3par(f, A0, f_p1, f_p2):
  return (
      20.0 * np.log10(A0)
      - 10.0 * np.log10(1.0 + (f / f_p1) ** 2)
      - 10.0 * np.log10(1.0 + (f / f_p2) ** 2)
  )


pip_3par = FitPipeline(
    model=modello_bode_2poli_3par,
    param_names=["A0", "f_p1", "f_p2"],
    p0=[4.48, 520e3, 1.3e6],
    limits={
        "A0": (1.0, 10.0),
        "f_p1": (5.0e4, 5.0e7),
        "f_p2": (5.0e4, 5.0e7),
    },
    run_minos=True,
    verbose=True,
)
res_3par = pip_3par.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_cas)

A0_3p = res_3par["A0"].valore
A0_3p_cas = res_3par["A0"].err_hesse
fp1_3p = res_3par["f_p1"].valore
fp1_3p_cas = res_3par["f_p1"].err_hesse
fp2_3p = res_3par["f_p2"].valore
fp2_3p_cas = res_3par["f_p2"].err_hesse
f3db_3p = float(freq_3db_2poli(fp1_3p, fp2_3p))

pip_mc_3par = FitPipeline(
    model=modello_bode_2poli_3par,
    param_names=["A0", "f_p1", "f_p2"],
    p0=[A0_3p, fp1_3p, fp2_3p],
    limits={
        "A0": (1.0, 10.0),
        "f_p1": (5.0e4, 5.0e7),
        "f_p2": (5.0e4, 5.0e7),
    },
    run_minos=False,
    verbose=False,
)

A0_mc_3p = np.empty(n_mc)
fp1_mc_3p = np.empty(n_mc)
fp2_mc_3p = np.empty(n_mc)
f3db_mc_3p = np.empty(n_mc)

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
    res_i = pip_mc_3par.fit(f_fit, G_db_pert, err_x=err_f, err_y=err_G_db_cas)
    A0_mc_3p[i] = res_i["A0"].valore
    fp1_mc_3p[i] = res_i["f_p1"].valore
    fp2_mc_3p[i] = res_i["f_p2"].valore
    f3db_mc_3p[i] = freq_3db_2poli(fp1_mc_3p[i], fp2_mc_3p[i])

A0_3p_sis = np.std(A0_mc_3p, ddof=1)
fp1_3p_sis = np.std(fp1_mc_3p, ddof=1)
fp2_3p_sis = np.std(fp2_mc_3p, ddof=1)
f3db_3p_sis = np.std(f3db_mc_3p, ddof=1)


# ==============================================================================
# MODELLO B: FIT A 2 PARAMETRI (f_p1, f_p2 LIBERI, A0 VINCOLATO DALLA VTC)
# ==============================================================================
def modello_bode_2poli_2par(f, f_p1, f_p2):
  return (
      20.0 * np.log10(A0_vtc)
      - 10.0 * np.log10(1.0 + (f / f_p1) ** 2)
      - 10.0 * np.log10(1.0 + (f / f_p2) ** 2)
  )


pip_2par = FitPipeline(
    model=modello_bode_2poli_2par,
    param_names=["f_p1", "f_p2"],
    p0=[520e3, 1.3e6],
    limits={
        "f_p1": (5.0e4, 5.0e7),
        "f_p2": (5.0e4, 5.0e7),
    },
    run_minos=True,
    verbose=True,
)
res_2par = pip_2par.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_cas)

fp1_2p = res_2par["f_p1"].valore
fp1_2p_cas = res_2par["f_p1"].err_hesse
fp2_2p = res_2par["f_p2"].valore
fp2_2p_cas = res_2par["f_p2"].err_hesse
f3db_2p = float(freq_3db_2poli(fp1_2p, fp2_2p))

fp1_mc_2p = np.empty(n_mc)
fp2_mc_2p = np.empty(n_mc)
f3db_mc_2p = np.empty(n_mc)

with warnings.catch_warnings():
  warnings.simplefilter("ignore", RuntimeWarning)
  for i in range(n_mc):
    vin_pert = vin_fit.copy()
    vout_pert = vout_fit.copy()
    for s in scale_in_uniche:
      vin_pert[vdiv_in_fit == s] *= 1.0 + rng.uniform(-delta_max, delta_max)
    for s in scale_out_uniche:
      vout_pert[vdiv_out_fit == s] *= 1.0 + rng.uniform(-delta_max, delta_max)

    A0_i = rng.normal(A0_vtc, sigma_A0_vtc_tot)
    G_db_pert = 20.0 * np.log10(vout_pert / vin_pert)

    pip_mc_2par_i = FitPipeline(
        model=lambda f, f_p1, f_p2, a=A0_i: (
            20.0 * np.log10(a)
            - 10.0 * np.log10(1.0 + (f / f_p1) ** 2)
            - 10.0 * np.log10(1.0 + (f / f_p2) ** 2)
        ),
        param_names=["f_p1", "f_p2"],
        p0=[fp1_2p, fp2_2p],
        limits={
            "f_p1": (5.0e4, 5.0e7),
            "f_p2": (5.0e4, 5.0e7),
        },
        run_minos=False,
        verbose=False,
    )
    res_i = pip_mc_2par_i.fit(f_fit, G_db_pert, err_x=err_f, err_y=err_G_db_cas)
    fp1_mc_2p[i] = res_i["f_p1"].valore
    fp2_mc_2p[i] = res_i["f_p2"].valore
    f3db_mc_2p[i] = freq_3db_2poli(fp1_mc_2p[i], fp2_mc_2p[i])

fp1_2p_sis = np.std(fp1_mc_2p, ddof=1)
fp2_2p_sis = np.std(fp2_mc_2p, ddof=1)
f3db_2p_sis = np.std(f3db_mc_2p, ddof=1)

# ==============================================================================
# 3. RIEPILOGO E CONFRONTO TRA I DUE MODELLI A 2 POLI
# ==============================================================================
print(
    "\n==========================================================================="
)
print("RIEPILOGO CONFRONTO FIT RISPOSTA IN FREQUENZA — MODELLI A 2 POLI")
print(
    "==========================================================================="
)

print(
    f"\n[1] Modello a 3 parametri (A0, f_p1, f_p2 liberi) — chi2/dof ="
    f" {res_3par.chi2_rid:.3f}:"
)
print(
    f"    A0     = {A0_3p:.4f} +/- {A0_3p_cas:.4f} (cas) +/- {A0_3p_sis:.4f}"
    " (sis)"
)
print(
    f"    f_p1   = {fp1_3p/1e3:.2f} +/- {fp1_3p_cas/1e3:.2f} (cas) +/-"
    f" {fp1_3p_sis/1e3:.2f} (sis) kHz"
)
print(
    f"    f_p2   = {fp2_3p/1e3:.2f} +/- {fp2_3p_cas/1e3:.2f} (cas) +/-"
    f" {fp2_3p_sis/1e3:.2f} (sis) kHz"
)
print(
    f"    f_-3dB = {f3db_3p/1e3:.2f} +/- {f3db_3p_sis/1e3:.2f} (sis) kHz"
    f" (atteso 1 polo: {fH_teor/1e3:.2f} kHz)"
)
phi_3p_478 = 180.0 - np.degrees(
    np.arctan(478e3 / fp1_3p) + np.arctan(478e3 / fp2_3p)
)
print(
    f"    Fase prevista a 478 kHz = {phi_3p_478:.2f} deg (sperimentale:"
    " 110.05 deg)"
)

print(
    "\n[2] Modello a 2 parametri (f_p1, f_p2 liberi, A0 ="
    f" {A0_vtc:.4f} da VTC) — chi2/dof = {res_2par.chi2_rid:.3f}:"
)
print(
    f"    f_p1   = {fp1_2p/1e3:.2f} +/- {fp1_2p_cas/1e3:.2f} (cas) +/-"
    f" {fp1_2p_sis/1e3:.2f} (sis) kHz"
)
print(
    f"    f_p2   = {fp2_2p/1e3:.2f} +/- {fp2_2p_cas/1e3:.2f} (cas) +/-"
    f" {fp2_2p_sis/1e3:.2f} (sis) kHz"
)
print(
    f"    f_-3dB = {f3db_2p/1e3:.2f} +/- {f3db_2p_sis/1e3:.2f} (sis) kHz"
    f" (atteso 1 polo: {fH_teor/1e3:.2f} kHz)"
)
phi_2p_478 = 180.0 - np.degrees(
    np.arctan(478e3 / fp1_2p) + np.arctan(478e3 / fp2_2p)
)
print(
    f"    Fase prevista a 478 kHz = {phi_2p_478:.2f} deg (sperimentale:"
    " 110.05 deg)"
)