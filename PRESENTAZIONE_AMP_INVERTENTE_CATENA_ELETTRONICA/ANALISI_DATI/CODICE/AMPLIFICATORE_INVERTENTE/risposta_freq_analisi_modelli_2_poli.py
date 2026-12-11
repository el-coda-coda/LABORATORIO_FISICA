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
# MODELLO C: RIPARAMETRIZZAZIONE ORTOGONALE (A0, f0 = sqrt(f_p1*f_p2), r = f_p2/f_p1)
# ==============================================================================
def modello_bode_2poli_ortogonale(f, A0, f_0, r):
  f_p1 = f_0 / np.sqrt(r)
  f_p2 = f_0 * np.sqrt(r)
  return (
      20.0 * np.log10(A0)
      - 10.0 * np.log10(1.0 + (f / f_p1) ** 2)
      - 10.0 * np.log10(1.0 + (f / f_p2) ** 2)
  )


f0_init = float(np.sqrt(fp1_3p * fp2_3p))
r_init = float(max(fp1_3p, fp2_3p) / min(fp1_3p, fp2_3p))

pip_orth = FitPipeline(
    model=modello_bode_2poli_ortogonale,
    param_names=["A0", "f_0", "r"],
    p0=[A0_3p, f0_init, r_init],
    limits={
        "A0": (1.0, 10.0),
        "f_0": (5.0e4, 5.0e7),
        "r": (1.0, 50.0),
    },
    run_minos=True,
    verbose=True,
)
res_orth = pip_orth.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_cas)

A0_orth = res_orth["A0"].valore
A0_orth_cas = res_orth["A0"].err_hesse
f0_orth = res_orth["f_0"].valore
f0_orth_cas = res_orth["f_0"].err_hesse
r_orth = res_orth["r"].valore
r_orth_cas = res_orth["r"].err_hesse

fp1_orth = float(f0_orth / np.sqrt(r_orth))
fp2_orth = float(f0_orth * np.sqrt(r_orth))
f3db_orth = float(freq_3db_2poli(fp1_orth, fp2_orth))

# Propagazione covarianza completa su f_p1(f_0, r) e f_p2(f_0, r)
cov_orth = getattr(res_orth, "cov", getattr(res_orth, "pcov", None))
if cov_orth is not None:
  cov_f0_r = np.asarray(cov_orth, dtype=float)[1:3, 1:3]
  grad_fp1 = np.array(
      [1.0 / np.sqrt(r_orth), -0.5 * f0_orth / (r_orth**1.5)], dtype=float
  )
  grad_fp2 = np.array(
      [np.sqrt(r_orth), 0.5 * f0_orth / np.sqrt(r_orth)], dtype=float
  )
  fp1_orth_cas = float(np.sqrt(max(float(grad_fp1 @ cov_f0_r @ grad_fp1), 0.0)))
  fp2_orth_cas = float(np.sqrt(max(float(grad_fp2 @ cov_f0_r @ grad_fp2), 0.0)))
else:
  fp1_orth_cas = float(
      fp1_orth * np.hypot(f0_orth_cas / f0_orth, 0.5 * r_orth_cas / r_orth)
  )
  fp2_orth_cas = float(
      fp2_orth * np.hypot(f0_orth_cas / f0_orth, 0.5 * r_orth_cas / r_orth)
  )

pip_mc_orth = FitPipeline(
    model=modello_bode_2poli_ortogonale,
    param_names=["A0", "f_0", "r"],
    p0=[A0_orth, f0_orth, r_orth],
    limits={
        "A0": (1.0, 10.0),
        "f_0": (5.0e4, 5.0e7),
        "r": (1.0, 50.0),
    },
    run_minos=False,
    verbose=False,
)

A0_mc_orth = np.empty(n_mc)
f0_mc_orth = np.empty(n_mc)
r_mc_orth = np.empty(n_mc)
fp1_mc_orth = np.empty(n_mc)
fp2_mc_orth = np.empty(n_mc)
f3db_mc_orth = np.empty(n_mc)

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
    res_i = pip_mc_orth.fit(f_fit, G_db_pert, err_x=err_f, err_y=err_G_db_cas)
    A0_mc_orth[i] = res_i["A0"].valore
    f0_mc_orth[i] = res_i["f_0"].valore
    r_mc_orth[i] = res_i["r"].valore
    fp1_mc_orth[i] = f0_mc_orth[i] / np.sqrt(r_mc_orth[i])
    fp2_mc_orth[i] = f0_mc_orth[i] * np.sqrt(r_mc_orth[i])
    f3db_mc_orth[i] = freq_3db_2poli(fp1_mc_orth[i], fp2_mc_orth[i])

A0_orth_sis = np.std(A0_mc_orth, ddof=1)
f0_orth_sis = np.std(f0_mc_orth, ddof=1)
r_orth_sis = np.std(r_mc_orth, ddof=1)
fp1_orth_sis = np.std(fp1_mc_orth, ddof=1)
fp2_orth_sis = np.std(fp2_mc_orth, ddof=1)
f3db_orth_sis = np.std(f3db_mc_orth, ddof=1)


# ==============================================================================
# MODELLO D: ORTOGONALE CON A0 FISSATO ALLA VTC (f_0, r LIBERI, A0 = A0_vtc)
# ==============================================================================
def modello_bode_2poli_orth_vtc(f, f_0, r):
  f_p1 = f_0 / np.sqrt(r)
  f_p2 = f_0 * np.sqrt(r)
  return (
      20.0 * np.log10(A0_vtc)
      - 10.0 * np.log10(1.0 + (f / f_p1) ** 2)
      - 10.0 * np.log10(1.0 + (f / f_p2) ** 2)
  )


f0_vtc_init = float(np.sqrt(fp1_2p * fp2_2p))
r_vtc_init = float(max(fp1_2p, fp2_2p) / min(fp1_2p, fp2_2p))

pip_orth_vtc = FitPipeline(
    model=modello_bode_2poli_orth_vtc,
    param_names=["f_0", "r"],
    p0=[f0_vtc_init, r_vtc_init],
    limits={
        "f_0": (5.0e4, 5.0e7),
        "r": (1.0, 50.0),
    },
    run_minos=True,
    verbose=True,
)
res_orth_vtc = pip_orth_vtc.fit(f_fit, G_db_exp, err_x=err_f, err_y=err_G_db_cas)

f0_ovtc = res_orth_vtc["f_0"].valore
f0_ovtc_cas = res_orth_vtc["f_0"].err_hesse
r_ovtc = res_orth_vtc["r"].valore
r_ovtc_cas = res_orth_vtc["r"].err_hesse

fp1_ovtc = float(f0_ovtc / np.sqrt(r_ovtc))
fp2_ovtc = float(f0_ovtc * np.sqrt(r_ovtc))
f3db_ovtc = float(freq_3db_2poli(fp1_ovtc, fp2_ovtc))

cov_ovtc = getattr(res_orth_vtc, "cov", getattr(res_orth_vtc, "pcov", None))
if cov_ovtc is not None:
  cov_f0_r_vtc = np.asarray(cov_ovtc, dtype=float)[:2, :2]
  grad_fp1_vtc = np.array(
      [1.0 / np.sqrt(r_ovtc), -0.5 * f0_ovtc / (r_ovtc**1.5)], dtype=float
  )
  grad_fp2_vtc = np.array(
      [np.sqrt(r_ovtc), 0.5 * f0_ovtc / np.sqrt(r_ovtc)], dtype=float
  )
  fp1_ovtc_cas = float(
      np.sqrt(max(float(grad_fp1_vtc @ cov_f0_r_vtc @ grad_fp1_vtc), 0.0))
  )
  fp2_ovtc_cas = float(
      np.sqrt(max(float(grad_fp2_vtc @ cov_f0_r_vtc @ grad_fp2_vtc), 0.0))
  )
else:
  fp1_ovtc_cas = float(
      fp1_ovtc * np.hypot(f0_ovtc_cas / f0_ovtc, 0.5 * r_ovtc_cas / r_ovtc)
  )
  fp2_ovtc_cas = float(
      fp2_ovtc * np.hypot(f0_ovtc_cas / f0_ovtc, 0.5 * r_ovtc_cas / r_ovtc)
  )

f0_mc_ovtc = np.empty(n_mc)
r_mc_ovtc = np.empty(n_mc)
fp1_mc_ovtc = np.empty(n_mc)
fp2_mc_ovtc = np.empty(n_mc)
f3db_mc_ovtc = np.empty(n_mc)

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

    pip_mc_ovtc_i = FitPipeline(
        model=lambda f, f_0, r, a=A0_i: (
            20.0 * np.log10(a)
            - 10.0 * np.log10(1.0 + (f / (f_0 / np.sqrt(r))) ** 2)
            - 10.0 * np.log10(1.0 + (f / (f_0 * np.sqrt(r))) ** 2)
        ),
        param_names=["f_0", "r"],
        p0=[f0_ovtc, r_ovtc],
        limits={
            "f_0": (5.0e4, 5.0e7),
            "r": (1.0, 50.0),
        },
        run_minos=False,
        verbose=False,
    )
    res_i = pip_mc_ovtc_i.fit(f_fit, G_db_pert, err_x=err_f, err_y=err_G_db_cas)
    f0_mc_ovtc[i] = res_i["f_0"].valore
    r_mc_ovtc[i] = res_i["r"].valore
    fp1_mc_ovtc[i] = f0_mc_ovtc[i] / np.sqrt(r_mc_ovtc[i])
    fp2_mc_ovtc[i] = f0_mc_ovtc[i] * np.sqrt(r_mc_ovtc[i])
    f3db_mc_ovtc[i] = freq_3db_2poli(fp1_mc_ovtc[i], fp2_mc_ovtc[i])

f0_ovtc_sis = np.std(f0_mc_ovtc, ddof=1)
r_ovtc_sis = np.std(r_mc_ovtc, ddof=1)
fp1_ovtc_sis = np.std(fp1_mc_ovtc, ddof=1)
fp2_ovtc_sis = np.std(fp2_mc_ovtc, ddof=1)
f3db_ovtc_sis = np.std(f3db_mc_ovtc, ddof=1)


# ==============================================================================
# 3. RIEPILOGO E CONFRONTO TRA I QUATTRO MODELLI A 2 POLI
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

print(
    f"\n[3] Modello ortogonale (A0, f_0 = sqrt(f_p1*f_p2), r = f_p2/f_p1) —"
    f" chi2/dof = {res_orth.chi2_rid:.3f}:"
)
print(
    f"    A0     = {A0_orth:.4f} +/- {A0_orth_cas:.4f} (cas) +/- {A0_orth_sis:.4f}"
    " (sis)"
)
print(
    f"    f_0    = {f0_orth/1e3:.2f} +/- {f0_orth_cas/1e3:.2f} (cas) +/-"
    f" {f0_orth_sis/1e3:.2f} (sis) kHz"
)
print(
    f"    r      = {r_orth:.4f} +/- {r_orth_cas:.4f} (cas) +/-"
    f" {r_orth_sis:.4f} (sis)"
)
print(
    f"    f_p1   = {fp1_orth/1e3:.2f} +/- {fp1_orth_cas/1e3:.2f} (cas) +/-"
    f" {fp1_orth_sis/1e3:.2f} (sis) kHz"
)
print(
    f"    f_p2   = {fp2_orth/1e3:.2f} +/- {fp2_orth_cas/1e3:.2f} (cas) +/-"
    f" {fp2_orth_sis/1e3:.2f} (sis) kHz"
)
print(
    f"    f_-3dB = {f3db_orth/1e3:.2f} +/- {f3db_orth_sis/1e3:.2f} (sis) kHz"
    f" (atteso 1 polo: {fH_teor/1e3:.2f} kHz)"
)
phi_orth_478 = 180.0 - np.degrees(
    np.arctan(478e3 / fp1_orth) + np.arctan(478e3 / fp2_orth)
)
print(
    f"    Fase prevista a 478 kHz = {phi_orth_478:.2f} deg (sperimentale:"
    " 110.05 deg)"
)

print(
    f"\n[4] Modello ortogonale con A0 fissato (A0 = {A0_vtc:.4f} da VTC, f_0, r) —"
    f" chi2/dof = {res_orth_vtc.chi2_rid:.3f}:"
)
print(
    f"    f_0    = {f0_ovtc/1e3:.2f} +/- {f0_ovtc_cas/1e3:.2f} (cas) +/-"
    f" {f0_ovtc_sis/1e3:.2f} (sis) kHz"
)
print(
    f"    r      = {r_ovtc:.4f} +/- {r_ovtc_cas/1e3 if False else r_ovtc_cas:.4f} (cas) +/-"
    f" {r_ovtc_sis:.4f} (sis)"
)
print(
    f"    f_p1   = {fp1_ovtc/1e3:.2f} +/- {fp1_ovtc_cas/1e3:.2f} (cas) +/-"
    f" {fp1_ovtc_sis/1e3:.2f} (sis) kHz"
)
print(
    f"    f_p2   = {fp2_ovtc/1e3:.2f} +/- {fp2_ovtc_cas/1e3:.2f} (cas) +/-"
    f" {fp2_ovtc_sis/1e3:.2f} (sis) kHz"
)
print(
    f"    f_-3dB = {f3db_ovtc/1e3:.2f} +/- {f3db_ovtc_sis/1e3:.2f} (sis) kHz"
    f" (atteso 1 polo: {fH_teor/1e3:.2f} kHz)"
)
phi_ovtc_478 = 180.0 - np.degrees(
    np.arctan(478e3 / fp1_ovtc) + np.arctan(478e3 / fp2_ovtc)
)
print(
    f"    Fase prevista a 478 kHz = {phi_ovtc_478:.2f} deg (sperimentale:"
    " 110.05 deg)"
)