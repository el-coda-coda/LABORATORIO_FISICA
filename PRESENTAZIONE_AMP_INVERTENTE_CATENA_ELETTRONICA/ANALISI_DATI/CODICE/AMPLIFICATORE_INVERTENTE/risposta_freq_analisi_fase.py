import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec
from LabPhysicsTools import FitPipeline, plot_typo

plot_typo.setup_academic_style()

# 1. Caricamento forme d'onda e metadati (ReadOsc / F0031)
data_dir = Path(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/MISURE_UTILI_AMP_INV/ALL0031"
)
df_w = pd.read_csv(data_dir / "waveforms.csv")

with open(data_dir / "metadata.json", encoding="utf-8") as f_meta:
    meta = json.load(f_meta)

t = df_w["time_s"].to_numpy(dtype=float)
v_ch1 = df_w["CH1_V"].to_numpy(dtype=float)
v_ch2 = df_w["CH2_V"].to_numpy(dtype=float)

# Scale verticali da metadata.json
vdiv_ch1 = float(meta["traces"]["CH1"]["vertical_scale"])
vdiv_ch2 = float(meta["traces"]["CH2"]["vertical_scale"])

# Modello fisico di risoluzione verticale:
# - "step_20div": minima lettura / suddivisione di 1/20 di divisione (uniforme -> / sqrt(12))
# - "adc_8bit": 8 bit (256 livelli) sull'escursione verticale di 8 divisioni (uniforme -> / sqrt(12))
metodo_risoluzione = "adc_8bit"  # "step_20div" oppure "adc_8bit"

def sigma_da_scala(vdiv: float, mode: str) -> float:
    if mode == "step_20div":
        passo = vdiv / 20.0
    elif mode == "adc_8bit":
        passo = (8.0 * vdiv) / 256.0
    else:
        raise ValueError(f"Modalità di risoluzione non riconosciuta: {mode}")
    return passo / np.sqrt(3.0)

sig1_val = sigma_da_scala(vdiv_ch1, metodo_risoluzione)
sig2_val = sigma_da_scala(vdiv_ch2, metodo_risoluzione)

sigma_v1 = np.full_like(v_ch1, sig1_val)
sigma_v2 = np.full_like(v_ch2, sig2_val)

# 2. Fit sinusoidale con FitPipeline su entrambi i canali
def modello_sinusoide(t_s, A, freq, phi, offset):
    return A * np.sin(2.0 * np.pi * freq * t_s + phi) + offset

pip_ch1 = FitPipeline(
    model=modello_sinusoide,
    param_names=["A", "freq", "phi", "offset"],
    p0=[0.53, 478e3, 0.0, 0.0],
    limits={"A": (0.01, 5.0), "freq": (400e3, 550e3), "phi": (-2 * np.pi, 2 * np.pi), "offset": (-1.0, 1.0)},
    run_minos=True,
    verbose=True,
)
res_ch1 = pip_ch1.fit(t, v_ch1, err_y=sigma_v1)

pip_ch2 = FitPipeline(
    model=modello_sinusoide,
    param_names=["A", "freq", "phi", "offset"],
    p0=[1.62, 478e3, np.pi / 2.0, 0.0],
    limits={"A": (0.01, 10.0), "freq": (400e3, 550e3), "phi": (-2 * np.pi, 2 * np.pi), "offset": (-1.0, 1.0)},
    run_minos=True,
    verbose=True,
)
res_ch2 = pip_ch2.fit(t, v_ch2, err_y=sigma_v2)

# Estrazione parametri e normalizzazione ampiezza positiva
A1, f1, phi1, off1 = res_ch1.valori()
A2, f2, phi2, off2 = res_ch2.valori()
err_A1 = res_ch1["A"].err_hesse
err_A2 = res_ch2["A"].err_hesse
err_phi1 = res_ch1["phi"].err_hesse
err_phi2 = res_ch2["phi"].err_hesse

if A1 < 0:
    A1 = -A1
    phi1 += np.pi
if A2 < 0:
    A2 = -A2
    phi2 += np.pi

# 3. Calcolo differenza di fase (CH2 rispetto a CH1)
dphi_rad = (phi2 - phi1) % (2.0 * np.pi)
dphi_deg = np.degrees(dphi_rad)
err_dphi_deg = np.degrees(np.sqrt(err_phi1**2 + err_phi2**2))

# Sfasamento rispetto all'inversione ideale (+180 deg)
lag_deg = dphi_deg - 180.0
if lag_deg > 180.0:
    lag_deg -= 360.0

f_media = 0.5 * (f1 + f2)
gain_fit = A2 / A1
err_gain_cas = gain_fit * np.sqrt((err_A1 / A1) ** 2 + (err_A2 / A2) ** 2)
gain_db = 20.0 * np.log10(gain_fit)

print("\n===========================================================================")
print(f"ANALISI FASE A f = {f_media/1e3:.3f} kHz (Acquisizione F0031 — {metodo_risoluzione})")
print("===========================================================================")
print(f"CH1 ({vdiv_ch1*1e3:.0f} mV/div): sigma_y = {sig1_val*1e3:.3f} mV | chi2/dof = {res_ch1.chi2_rid:.3f}")
print(f"CH2 ({vdiv_ch2*1e3:.0f} mV/div): sigma_y = {sig2_val*1e3:.3f} mV | chi2/dof = {res_ch2.chi2_rid:.3f}")
print(f"V_in,pp (fit)  = {2*A1:.4f} +/- {2*err_A1:.4f} V | V_out,pp (fit) = {2*A2:.4f} +/- {2*err_A2:.4f} V")
print(f"Guadagno |H|   = {gain_fit:.4f} +/- {err_gain_cas:.4f} ({gain_db:.2f} dB)")
print(f"Sfasamento totale (CH2 - CH1)      = {dphi_deg:.3f} +/- {err_dphi_deg:.3f} deg (atteso 1 polo: 135.0 deg)")
print(f"Ritardo oltre inversione (180 deg) = {lag_deg:.3f} +/- {err_dphi_deg:.3f} deg (atteso 1 polo: -45.0 deg)")
print("===========================================================================")

# 4. Grafico delle forme d'onda + residui normalizzati
fig = plt.figure(figsize=(6.8, 5.4))
gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
gs.update(hspace=0.0)

ax_main = fig.add_subplot(gs[0, 0])
ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

t_us = t * 1e6
t_dense = np.linspace(t.min(), t.max(), 2000)
t_dense_us = t_dense * 1e6

ax_main.plot(
    t_us,
    v_ch1,
    ".",
    markersize=1.8,
    color="#d99b00",
    alpha=0.45,
    label=rf"$V_{{\mathrm{{in}}}}$ (CH1, ${vdiv_ch1*1e3:.0f}\,\mathrm{{mV/div}}$)",
)
ax_main.plot(
    t_us,
    v_ch2,
    ".",
    markersize=1.8,
    color="#1f77b4",
    alpha=0.45,
    label=rf"$V_{{\mathrm{{out}}}}$ (CH2, ${vdiv_ch2*1e3:.0f}\,\mathrm{{mV/div}}$)",
)

ax_main.plot(
    t_dense_us,
    modello_sinusoide(t_dense, *res_ch1.valori()),
    color="#b37400",
    lw=1.4,
    label=rf"Fit CH1 ($V_{{\mathrm{{pp}}}} = {2*A1:.3f}\,\mathrm{{V}}$)",
)
ax_main.plot(
    t_dense_us,
    modello_sinusoide(t_dense, *res_ch2.valori()),
    color="#0b4f8a",
    lw=1.4,
    label=rf"Fit CH2 ($V_{{\mathrm{{pp}}}} = {2*A2:.3f}\,\mathrm{{V}}$, $\Delta\phi = {dphi_deg:.1f}^\circ$)",
)

t_pk2 = (np.pi / 2.0 - phi2) / (2.0 * np.pi * f2)
while t_pk2 < -1.0e-6:
    t_pk2 += 1.0 / f2
t_pk1 = (np.pi / 2.0 - phi1) / (2.0 * np.pi * f1)
while t_pk1 < t_pk2:
    t_pk1 += 1.0 / f1

dt_ns = (t_pk1 - t_pk2) * 1e9
ax_main.axvline(t_pk2 * 1e6, color="#0b4f8a", ls=":", lw=1.0)
ax_main.axvline(t_pk1 * 1e6, color="#b37400", ls=":", lw=1.0)
ax_main.annotate(
    "",
    xy=(t_pk1 * 1e6, 1.78),
    xytext=(t_pk2 * 1e6, 1.78),
    arrowprops=dict(arrowstyle="<->", color="black", lw=1.0),
)
ax_main.text(
    0.5 * (t_pk1 + t_pk2) * 1e6,
    1.85,
    rf"$\Delta\phi = {dphi_deg:.1f}^\circ$ ($\Delta t = {dt_ns:.0f}\,\mathrm{{ns}}$)",
    ha="center",
    va="bottom",
    fontsize=8.5,
)

step = 5
res_norm1 = res_ch1.residui / sigma_v1
res_norm2 = res_ch2.residui / sigma_v2

ax_res.plot(t_us[::step], res_norm1[::step], "o", markersize=2.0, color="#b37400", alpha=0.75, label="CH1")
ax_res.plot(t_us[::step], res_norm2[::step], "o", markersize=2.0, color="#0b4f8a", alpha=0.75, label="CH2")
ax_res.axhline(0.0, color="black", ls="--", lw=1.0)

plot_typo.apply_academic_ticks_and_grid(ax_main, scale_x="linear", scale_y="linear")
plot_typo.apply_academic_ticks_and_grid(ax_res, scale_x="linear", scale_y="linear")
ax_main.tick_params(axis="x", labelbottom=False)

ax_main.set_xlim(t_us.min(), t_us.max())
ax_main.set_ylim(-2.1, 2.25)
ax_main.yaxis.set_major_locator(ticker.MultipleLocator(0.5))

max_res_norm = max(np.max(np.abs(res_norm1)), np.max(np.abs(res_norm2)))
y_res_lim = max(3.0, 1.15 * max_res_norm)
ax_res.set_ylim(-y_res_lim, y_res_lim)
ax_res.yaxis.set_major_locator(ticker.MultipleLocator(2.0))

ax_main.set_ylabel(r"Tensione $V(t)$ $[\mathrm{V}]$")
ax_res.set_ylabel(r"Residui $[\sigma]$")
ax_res.set_xlabel(r"Tempo $t$ $[\mu\mathrm{s}]$")

ax_main.legend(
    loc="lower left",
    ncol=2,
    frameon=True,
    fancybox=False,
    facecolor="white",
    edgecolor="black",
    framealpha=1.0,
    borderpad=0.35,
    handlelength=1.4,
    fontsize=8.2,
)

fig.savefig(
    "/home/andrea/Desktop/appunti_uni/LABORATORIO_FISICA/PRESENTAZIONE_AMP_INVERTENTE_CATENA_ELETTRONICA/PRESENTAZIONE/IMMAGINI/waveform_fase_478kHz.pdf",
    format="pdf",
    bbox_inches="tight",
    pad_inches=0.02,
    dpi=300,
)
plt.show()