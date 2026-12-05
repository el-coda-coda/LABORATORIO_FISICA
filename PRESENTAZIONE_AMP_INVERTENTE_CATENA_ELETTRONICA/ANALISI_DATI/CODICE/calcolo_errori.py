import numpy as np

# Amplificatore invertente

## Resistenza di feedback amplificatore invertente
R_f = 67.19e3
sigma_digit_R_f = 27.5445

print(f"R_f = {R_f:.6g} Ohm, sigma_digit_R_f = {sigma_digit_R_f:.6g} Ohm")
  
## Resistenza di ingresso amplificatore invertente
R_1 = 14.997e3    
sigma_digit_R_1 = 4.6188

print(f"R_1 = {R_1:.6g} Ohm, sigma_digit_R_1 = {sigma_digit_R_1:.6g} Ohm")

## Amplicazione teorica
A_teorica = -R_f / R_1
sigma_A_teorica = A_teorica * np.sqrt((sigma_digit_R_f / R_f) ** 2 + (sigma_digit_R_1 / R_1) ** 2)

print(f"A_teorica = {A_teorica:.6g}, sigma_A_teorica = {sigma_A_teorica:.6g}")

# Preamplificatore

## Resistenza di feedback preamplificatore (MTX3292, fondoscala 1 MOhm)
R_f_pre = 825.14e3
sigma_tot_R_f_pre = 336.66
sigma_digit_R_f_pre = 46.188

print(
    f"R_f_pre = {R_f_pre:.6g} Ohm, sigma_tot_R_f_pre = {sigma_tot_R_f_pre:.6g}"
    f" Ohm"
)

## Resistenza di ingresso / ramo preamplificatore (dalla tabella: 67.243 kOhm)
R_in_pre = 67.243e3
sigma_digit_R_in_pre = 4.6188  # aggiorna se hai il sigma_tot dedicato per R_in_pre

print(
    f"R_in_pre = {R_in_pre:.6g} Ohm, sigma_digit_R_in_pre ="
    f" {sigma_digit_R_in_pre:.6g} Ohm"
)

## Capacità di feedback preamplificatore (MTX3292, fondoscala 1 nF)
C_f_pre = 209e-12
sigma_tot_C_f_pre = 9.17062e-12
sigma_digit_C_f_pre = 8.66025e-12

print(
    f"C_f_pre = {C_f_pre:.6g} F, sigma_tot_C_f_pre = {sigma_tot_C_f_pre:.6g} F"
)

## Capacità cavetti / fondo scala (MTX3292, fondoscala 1 nF)
C_cav_pre = 29e-12
sigma_tot_C_cav_pre = 8.67036e-12
sigma_digit_C_cav_pre = 8.66025e-12

print(
    f"C_cav_pre = {C_cav_pre:.6g} F, sigma_tot_C_cav_pre ="
    f" {sigma_tot_C_cav_pre:.6g} F"
)

# Tensione di ingresso preamplificatore (MTX3292, fondoscala 10 V)
V_in_pre = 1.02  # oppure -1.02 V se mantieni il segno
sigma_tot_V_in_pre = 0.000494515
sigma_digit_V_in_pre = 0.00046188

print(
    f"V_in_pre = {V_in_pre:.6g} V, sigma_tot_V_in_pre ="
    f" {sigma_tot_V_in_pre:.6g} V"
)

## Costante di tempo del ramo di feedback (tau = R_f_pre * C_f_pre) e frequenza di taglio
tau_f_pre = R_f_pre * C_f_pre
sigma_tau_f_pre = tau_f_pre * np.sqrt(
    (sigma_tot_R_f_pre / R_f_pre) ** 2 + (sigma_tot_C_f_pre / C_f_pre) ** 2
)

fc_f_pre = 1.0 / (2.0 * np.pi * tau_f_pre)
sigma_fc_f_pre = fc_f_pre * (sigma_tau_f_pre / tau_f_pre)

print(f"tau_f_pre = {tau_f_pre:.6g} s, sigma_tau_f_pre = {sigma_tau_f_pre:.6g} s")
print(f"fc_f_pre  = {fc_f_pre:.6g} Hz, sigma_fc_f_pre = {sigma_fc_f_pre:.6g} Hz")

## Guadagno resistivo nominale (-R_f_pre / R_in_pre) se pertinente allo stadio
A_pre_res = -R_f_pre / R_in_pre
sigma_A_pre_res = np.abs(A_pre_res) * np.sqrt(
    (sigma_tot_R_f_pre / R_f_pre) ** 2
    + (sigma_digit_R_in_pre / R_in_pre) ** 2
)

print(
    f"A_pre_res = {A_pre_res:.6g}, sigma_A_pre_res = {sigma_A_pre_res:.6g}"
)