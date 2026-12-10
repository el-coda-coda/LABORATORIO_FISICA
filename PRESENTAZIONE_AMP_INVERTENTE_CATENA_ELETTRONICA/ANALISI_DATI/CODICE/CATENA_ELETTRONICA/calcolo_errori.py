import numpy as np
from calcolo_errori_strumenti import calcola_incertezza_dmm


def misura(nome: str, valore: float, grandezza: str, unita: str, strumento: str = "MTX3292"):
    """Calcola le incertezze del DMM, stampa nel formato standard e restituisce
    (sigma_digit, sigma_scala, sigma_tot)."""
    res = calcola_incertezza_dmm(valore, grandezza, strumento)
    sd, ss, st, fs = res["sigma_digit"], res["sigma_scala"], res["sigma_tot"], res["fondoscala"]
    print(
        f"{nome} = {valore:.6g} {unita}, "
        f"dig = {sd:.6g} {unita}, "
        f"scala = {ss:.6g} {unita}, "
        f"tot = {st:.6g} {unita}"
        f" (fs = {fs:.6g} {unita})"
    )
    return sd, ss, st, fs


# Amplificatore invertente

print("##Amplificatore invertente##")

## Resistenza di feedback amplificatore invertente
R_f = 67.19e3
sigma_digit_R_f, sigma_scala_R_f, sigma_tot_R_f, fondoscala_R_f = misura("R_f", R_f, "R", "Ohm")

## Resistenza di ingresso amplificatore invertente
R_1 = 14.997e3
sigma_digit_R_1, sigma_scala_R_1, sigma_tot_R_1, fondoscala_R_1 = misura("R_1", R_1, "R", "Ohm")
Vp = 14.940
Vn = 14.938
sigma_digit_Vp, sigma_scala_Vp, sigma_tot_Vp, fondoscala_Vp = misura("Vp", Vp, "VDC", "V")
sigma_digit_Vn, sigma_scala_Vn, sigma_tot_Vn, fondoscala_Vn = misura("Vn", Vn, "VDC", "V")

## Amplificazione teorica (l'errore di scala si elide con il rapporto (stesso fondo scala))
A_teorica = -R_f / R_1
sigma_A_teorica = abs(A_teorica) * np.sqrt(
    (sigma_digit_R_f / R_f) ** 2 + (sigma_digit_R_1 / R_1) ** 2
)

print(f"A_teorica = {A_teorica:.6g}, sigma_A_teorica = {sigma_A_teorica:.6g}")

noise_gain = 1.0 - A_teorica
sigma_noise_gain = abs(noise_gain) * np.sqrt(
    (sigma_digit_R_f / R_f) ** 2 + (sigma_digit_R_1 / R_1) ** 2
)
print(f"Noise gain = {noise_gain:.6g}, sigma_noise_gain = {sigma_noise_gain:.6g}")

err_scala_sonde = 0.032  # ±3.2% per canale (sonde e oscilloscopio)
sigma_sonde = err_scala_sonde / np.sqrt(3.0)  # distribuzione uniforme
m = 4.480198e+00
sigma_m_sonde = m * sigma_sonde * np.sqrt(2)

print(f"m = {m:.6g}, sigma_m_sonde = {sigma_m_sonde:.6g} (sist, sonde)")

#stima sperimentale amplificazione
Vin = 1.01
Vout = 4.54
A_exp = -Vout / Vin
sigma_Vin_cas = 0.132 * 0.1 / np.sqrt(3)
sigma_Vout_cas = 0.610 * 0.1 / np.sqrt(3)
sigma_Vin_sis = 0.032 * Vin / np.sqrt(3)
sigma_Vout_sis = 0.032 * Vout / np.sqrt(3)
sigma_A_exp_cas = np.abs(A_exp) * np.sqrt(
    (sigma_Vin_cas / Vin) ** 2 + (sigma_Vout_cas / Vout) ** 2
)
sigma_A_exp_sis = np.abs(A_exp) * np.sqrt(2.0/3.0)*0.032
sigma_A_exp_tot = np.sqrt(sigma_A_exp_cas**2 + sigma_A_exp_sis**2)
print(f"Vin = {Vin:.6g}, cas = {sigma_Vin_cas:.6g}, sis = {sigma_Vin_sis:.6g}")
print(f"Vout = {Vout:.6g}, cas = {sigma_Vout_cas:.6g}, sis = {sigma_Vout_sis:.6g}")
print(f"A_exp = {A_exp:.6g}, cas = {sigma_A_exp_cas:.6g}, sis = {sigma_A_exp_sis:.6g}, tot = {sigma_A_exp_tot:.6g}")

t_A = np.abs(A_teorica - A_exp) / np.sqrt(sigma_A_teorica**2 + sigma_A_exp_tot**2)
print(f"t_A = {t_A:.6g} (confronto A_teorica vs A_exp)")

#Amplificazione freq taglio
Vin = 1.02
Vout = 3.24
Adb = 20 * np.log10(Vout/Vin)
sigma_Vin_cas = 0.2 * 0.1 / np.sqrt(3)
sigma_Vout_cas = 0.5 * 0.1 /np.sqrt(3)
sigma_Vin_sis = 0.032 * Vin / np.sqrt(3)
sigma_Vout_sis = 0.032 * Vout / np.sqrt(3)
sigma_Adb_cas = 20 / np.log(10) * np.sqrt(
    (sigma_Vin_cas/Vin)**2 + (sigma_Vout_cas/Vout)**2
)
sigma_Adb_sis = 20 / np.log(10) * np.sqrt(
    (sigma_Vin_sis/Vin)**2 + (sigma_Vout_sis/Vout)**2
)
sigma_Adb_tot = np.sqrt(sigma_Adb_cas**2 + sigma_Adb_sis**2)
print(f"Vin = {Vin:.6g}, cas = {sigma_Vin_cas:.6g}, sis = {sigma_Vin_sis:.6g}")
print(f"Vout = {Vout:.6g}, cas = {sigma_Vout_cas:.6g}, sis = {sigma_Vout_sis:.6g}")
print(f"A_dB = {Adb:.6g}, cas = {sigma_Adb_cas:.6g}, sis = {sigma_Adb_sis:.6g}, tot = {sigma_Adb_tot:.6g}")

f_H = 478.0       # kHz (valore misurato alla soglia -3 dB)
f = f_H           # valutazione delle derivate su f = f_H
V_in = 1.02       # V
V_out = 3.24      # V
A_0 = 4.4744      # guadagno in banda passante (es. 4.60 / 1.02; oppure 4.4802 da VTC)

# Scale V/div e incertezza relativa di guadagno (es. +/- 3.2% uniforme -> 0.032 / sqrt(3))
vdiv_in = 0.2     # V/div
vdiv_out = 0.5    # V/div
eps_gain = 0.032 / np.sqrt(3.0)

# 1) Incertezze CASUALI (lettura 0.1 div / sqrt(3))
sigma_Vin_cas = 0.1 * vdiv_in / np.sqrt(3.0)
sigma_Vout_cas = 0.1 * vdiv_out / np.sqrt(3.0)
sigma_A0_cas = 0.027

# 2) Incertezze SISTEMATICHE (scala verticale; se A_0 viene da VTC con scale diverse, sqrt(2)*eps_gain)
sigma_Vin_sis = eps_gain * V_in
sigma_Vout_sis = eps_gain * V_out
sigma_A0_sis = 0.0821

# A_dB al taglio
A_lin = V_out / V_in
Adb = 20.0 * np.log10(A_lin)
sigma_Adb_cas = (20.0 / np.log(10.0)) * np.sqrt(
    (sigma_Vout_cas / V_out) ** 2 + (sigma_Vin_cas / V_in) ** 2
)
sigma_Adb_sis = (20.0 / np.log(10.0)) * np.sqrt(
    (sigma_Vout_sis / V_out) ** 2 + (sigma_Vin_sis / V_in) ** 2
)
sigma_A_exp_tot = np.sqrt(sigma_Adb_cas ** 2 + sigma_Adb_sis ** 2)

# Le tre derivate parziali (in modulo)
ratio2 = (A_0 * V_in / V_out) ** 2
factor = (f_H ** 2 / f) * ratio2

df_dVout = abs((1.0 / V_out) * factor)
df_dVin = abs((1.0 / V_in) * factor)
df_dA0 = abs((1.0 / A_0) * factor)

# Contributi casuali [kHz]
c_cas_Vout = df_dVout * sigma_Vout_cas
c_cas_Vin = df_dVin * sigma_Vin_cas
c_cas_A0 = df_dA0 * sigma_A0_cas
c_cas_knob = 1.0 / np.sqrt(3.0)  # +/- 1 kHz uniforme

sigma_fH_cas_2var = np.sqrt(
    c_cas_Vout ** 2 + c_cas_Vin ** 2 + c_cas_knob ** 2
)
sigma_fH_sis_2var = np.sqrt(
    (df_dVout * sigma_Vout_sis) ** 2 + (df_dVin * sigma_Vin_sis) ** 2
)
sigma_fH_tot_2var = np.sqrt(sigma_fH_cas_2var ** 2 + sigma_fH_sis_2var ** 2)

# Caso 2: propagazione da Vin, Vout, A_0 e manopola
sigma_fH_cas_3var = np.sqrt(
    c_cas_Vout ** 2 + c_cas_Vin ** 2 + c_cas_A0 ** 2 + c_cas_knob ** 2
)
sigma_fH_sis_3var = np.sqrt(
    (df_dVout * sigma_Vout_sis) ** 2
    + (df_dVin * sigma_Vin_sis) ** 2
    + (df_dA0 * sigma_A0_sis) ** 2
)
sigma_fH_tot_3var = np.sqrt(sigma_fH_cas_3var ** 2 + sigma_fH_sis_3var ** 2)

print(f"Vin = {V_in:.6g}, cas = {sigma_Vin_cas:.6g}, sis = {sigma_Vin_sis:.6g}")
print(f"Vout = {V_out:.6g}, cas = {sigma_Vout_cas:.6g}, sis = {sigma_Vout_sis:.6g}")
print(f"A_dB = {Adb:.6g}, cas = {sigma_Adb_cas:.6g}, sis = {sigma_Adb_sis:.6g}, tot = {sigma_A_exp_tot:.6g}")
print(f"A_0 = {A_0:.6g}, cas = {sigma_A0_cas:.6g}, sis = {sigma_A0_sis:.6g}")
print(f"f_H (2 var) = {f_H:.6g}, cas = {sigma_fH_cas_2var:.6g}, sis = {sigma_fH_sis_2var:.6g}, tot = {sigma_fH_tot_2var:.6g}")
print(f"f_H (3 var) = {f_H:.6g}, cas = {sigma_fH_cas_3var:.6g}, sis = {sigma_fH_sis_3var:.6g}, tot = {sigma_fH_tot_3var:.6g}")
# Preamplificatore

print("\n##Preamplificatore##")

## Resistenza di feedback preamplificatore (MTX3292, fondoscala 1 MOhm)
R_f_pre = 825.14e3
sigma_digit_R_f_pre, sigma_scala_R_f_pre, sigma_tot_R_f_pre, fondoscala_R_f_pre = misura("R_f_pre", R_f_pre, "R", "Ohm")

## Resistenza di ingresso / ramo preamplificatore (MTX3292, fondoscala 100 kOhm)
R_in_pre = 67.243e3
sigma_digit_R_in_pre, sigma_scala_R_in_pre, sigma_tot_R_in_pre, fondoscala_R_in_pre = misura("R_in_pre", R_in_pre, "R", "Ohm")

## Capacità di feedback preamplificatore (MTX3292, fondoscala 1 nF)
C_f_pre = 209e-12
sigma_digit_C_f_pre, sigma_scala_C_f_pre, sigma_tot_C_f_pre, fondoscala_C_f_pre = misura("C_f_pre", C_f_pre, "C", "F")

## Capacità cavetti / fondo scala (MTX3292, fondoscala 1 nF)
C_cav_pre = 29e-12
sigma_digit_C_cav_pre, sigma_scala_C_cav_pre, sigma_tot_C_cav_pre, fondoscala_C_cav_pre = misura("C_cav_pre", C_cav_pre, "C", "F")

## Tensione di ingresso preamplificatore (MTX3292, fondoscala 10 V)
V_in_pre = 1.02  # oppure -1.02 V se mantieni il segno
sigma_digit_V_in_pre, sigma_scala_V_in_pre, sigma_tot_V_in_pre, fondoscala_V_in_pre = misura("V_in_pre", V_in_pre, "VDC", "V")

## Costante di tempo del ramo di feedback (tau = R_f_pre * C_f_pre) e frequenza di taglio
tau_f_pre = R_f_pre * C_f_pre
sigma_tau_f_pre = tau_f_pre * np.sqrt(
    (sigma_tot_R_f_pre / R_f_pre) ** 2 + (sigma_tot_C_f_pre / C_f_pre) ** 2
)

fc_f_pre = 1.0 / (2.0 * np.pi * tau_f_pre)
sigma_fc_f_pre = fc_f_pre * (sigma_tau_f_pre / tau_f_pre)

print(f"tau_f_pre = {tau_f_pre:.6g} s, sigma_tau_f_pre = {sigma_tau_f_pre:.6g} s")
print(f"fc_f_pre  = {fc_f_pre:.6g} Hz, sigma_fc_f_pre = {sigma_fc_f_pre:.6g} Hz")

## Guadagno resistivo nominale (-R_f_pre / R_in_pre)
A_pre_res = -R_f_pre / R_in_pre
sigma_A_pre_res = np.abs(A_pre_res) * np.sqrt(
    (sigma_tot_R_f_pre / R_f_pre) ** 2 + (sigma_digit_R_in_pre / R_in_pre) ** 2
)

print(f"A_pre_res = {A_pre_res:.6g}, sigma_A_pre_res = {sigma_A_pre_res:.6g}")


print("\n##Catena completa##")

# Catena completa — Capacità con correzione cavetti/fondoscala (MTX3292, 1 nF)

# --- 1. Capacità di feedback preamplificatore (Cpre) ---
C_f_pre = 209e-12
sigma_digit_C_f_pre, sigma_scala_C_f_pre, sigma_tot_C_f_pre, fondoscala_C_f_pre = misura(
    "C_f_pre", C_f_pre, "C", "F"
)

C_cav_pre = 29e-12
sigma_digit_C_cav_pre, sigma_scala_C_cav_pre, sigma_tot_C_cav_pre, fondoscala_C_cav_pre = misura(
    "C_cav_pre", C_cav_pre, "C", "F"
)

C_f_pre_ok = C_f_pre - C_cav_pre
sigma_digit_C_f_pre_ok = np.sqrt(sigma_digit_C_f_pre**2 + sigma_digit_C_cav_pre**2)
sigma_scala_C_f_pre_ok = np.abs(sigma_scala_C_f_pre - sigma_scala_C_cav_pre)
sigma_tot_C_f_pre_ok = np.sqrt(sigma_digit_C_f_pre_ok**2 + sigma_scala_C_f_pre_ok**2)

print(
    f"C_f_pre_ok (Cpre)  = {C_f_pre_ok * 1e12:.2f} +/- {sigma_tot_C_f_pre_ok * 1e12:.2f} pF "
    f"(digit: {sigma_digit_C_f_pre_ok * 1e12:.2f} pF, scala: {sigma_scala_C_f_pre_ok * 1e12:.2f} pF)"
)

# --- 2. Primo condensatore shaper (Csh1) ---
# Sostituisci valore letto e capacità cavetti/zero se diversi
C_sh1 = 171e-12
sigma_digit_C_sh1, sigma_scala_C_sh1, sigma_tot_C_sh1, fondoscala_C_sh1 = misura(
    "C_sh1", C_sh1, "C", "F"
)

C_cav_sh1 = 19e-12
sigma_digit_C_cav_sh1, sigma_scala_C_cav_sh1, sigma_tot_C_cav_sh1, fondoscala_C_cav_sh1 = misura(
    "C_cav_sh1", C_cav_sh1, "C", "F"
)

C_sh1_ok = C_sh1 - C_cav_sh1
sigma_digit_C_sh1_ok = np.sqrt(sigma_digit_C_sh1**2 + sigma_digit_C_cav_sh1**2)
sigma_scala_C_sh1_ok = np.abs(sigma_scala_C_sh1 - sigma_scala_C_cav_sh1)
sigma_tot_C_sh1_ok = np.sqrt(sigma_digit_C_sh1_ok**2 + sigma_scala_C_sh1_ok**2)

print(
    f"C_sh1_ok (Csh1)    = {C_sh1_ok * 1e12:.2f} +/- {sigma_tot_C_sh1_ok * 1e12:.2f} pF "
    f"(digit: {sigma_digit_C_sh1_ok * 1e12:.2f} pF, scala: {sigma_scala_C_sh1_ok * 1e12:.2f} pF)"
)

# --- 3. Secondo condensatore shaper (Csh2) ---
# Sostituisci valore letto e capacità cavetti/zero se diversi
C_sh2 = 171e-12
sigma_digit_C_sh2, sigma_scala_C_sh2, sigma_tot_C_sh2, fondoscala_C_sh2 = misura(
    "C_sh2", C_sh2, "C", "F"
)

C_cav_sh2 = 19e-12
sigma_digit_C_cav_sh2, sigma_scala_C_cav_sh2, sigma_tot_C_cav_sh2, fondoscala_C_cav_sh2 = misura(
    "C_cav_sh2", C_cav_sh2, "C", "F"
)

C_sh2_ok = C_sh2 - C_cav_sh2
sigma_digit_C_sh2_ok = np.sqrt(sigma_digit_C_sh2**2 + sigma_digit_C_cav_sh2**2)
sigma_scala_C_sh2_ok = np.abs(sigma_scala_C_sh2 - sigma_scala_C_cav_sh2)
sigma_tot_C_sh2_ok = np.sqrt(sigma_digit_C_sh2_ok**2 + sigma_scala_C_sh2_ok**2)

print(
    f"C_sh2_ok (Csh2)    = {C_sh2_ok * 1e12:.2f} +/- {sigma_tot_C_sh2_ok * 1e12:.2f} pF "
    f"(digit: {sigma_digit_C_sh2_ok * 1e12:.2f} pF, scala: {sigma_scala_C_sh2_ok * 1e12:.2f} pF)"
)