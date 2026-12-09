from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from LabPhysicsTools import FitPipeline

# ================= SWITCH CON / SENZA BIAS =================
USE_BIAS = True  # False -> catena senza bias | True -> catena con bias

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
        "a0_p0": 6.8,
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

rng = np.random.default_rng(42)
n_mc = 5000
delta_max = 0.032
scale_in_uniche = np.unique(vdiv_in_fit)
scale_out_uniche = np.unique(vdiv_out_fit)

a0_p0 = float(cfg["a0_p0"])
a0_lim = cfg["a0_lim"]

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

pip_mc_2p = FitPipeline(
    model=modello_bode_2poli_deg,
    param_names=["A0", "f_p"],
    p0=[A0_a, fp_a],
    limits={"A0": a0_lim, "f_p": (500.0, 200e3)},
    run_minos=False,
    verbose=False,
)

A0_mc_a = np.empty(n_mc)
fp_mc_a = np.empty(n_mc)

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
    res_i = pip_mc_2p.fit(f_fit, G_db_pert, err_x=err_f, err_y=err_G_db_cas)
    A0_mc_a[i] = res_i["A0"].valore
    fp_mc_a[i] = res_i["f_p"].valore

A0_a_sis = float(np.std(A0_mc_a, ddof=1))
fp_a_sis = float(np.std(fp_mc_a, ddof=1))
f3db_a_sis = fp_a_sis * k_3db_2p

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


def calcola_f3db_2poli(f1: float, f2: float) -> float:
  return float(
      brentq(
          lambda f: (1.0 + (f / f1) ** 2) * (1.0 + (f / f2) ** 2) - 2.0,
          1.0,
          1e7,
      )
  )


pip_3p = FitPipeline(
    model=modello_bode_2poli_dist,
    param_names=["A0", "f_1", "f_2"],
    p0=[a0_p0, 11.5e3, 12.5e3],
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

# ==============================================================================
# RIEPILOGO
# ==============================================================================
print(
    "\n==========================================================================="
)
print(f"RIEPILOGO BODE CATENA COMPLETA [{cfg['tag'].upper()}]")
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
    f"[{20*np.log10(A0_a):.2f} dB]"
)
print(
    f"    f_p    = {fp_a/1e3:.2f} +/- {fp_a_cas/1e3:.2f} (cas) +/- {fp_a_sis/1e3:.2f} (sis) kHz"
)
print(
    f"    f_-3dB = {f3db_a/1e3:.2f} +/- {f3db_a_cas/1e3:.2f} (cas) +/- {f3db_a_sis/1e3:.2f} (sis) kHz"
)

t_f3db_teor = np.abs(f3db_a - f3db_teor) / np.sqrt(
    f3db_a_cas**2 + f3db_a_sis**2
)
t_f3db_exp = np.abs(f3db_a - f3db_exp_tab) / np.sqrt(
    f3db_a_cas**2 + f3db_a_sis**2
)
print(
    f"    Compatibilità f_-3dB vs teorico ({f3db_teor/1e3:.2f} kHz): t = {t_f3db_teor:.2f} sigma"
)
print(
    f"    Compatibilità f_-3dB vs misura diretta ({f3db_exp_tab/1e3:.2f} kHz): t = {t_f3db_exp:.2f} sigma"
)

print(
    f"\n[B] Modello a 2 poli distinti (A0, f_1, f_2) — chi2/dof = {res_3p.chi2_rid:.3f}:"
)
print(
    f"    A0     = {A0_b:.3f} +/- {A0_b_cas:.3f} (cas) [{20*np.log10(A0_b):.2f} dB]"
)
print(f"    f_1    = {f1_b/1e3:.2f} +/- {f1_b_cas/1e3:.2f} (cas) kHz")
print(f"    f_2    = {f2_b/1e3:.2f} +/- {f2_b_cas/1e3:.2f} (cas) kHz")
print(f"    f_-3dB = {f3db_b/1e3:.2f} kHz")
print(
    "==========================================================================="
)