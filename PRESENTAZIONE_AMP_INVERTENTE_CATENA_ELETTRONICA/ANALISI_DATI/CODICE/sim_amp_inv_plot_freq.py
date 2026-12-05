import re
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from LabPhysicsTools import plot_typo

RAW_DATA = """
freq_01 | f=    0.1 kHz | Vout_exp= 4.60 V2_sim=4.5556 | A_exp=13.08 dB A_sim= 13.03 dB
freq_02 | f=    0.2 kHz | Vout_exp= 4.60 V2_sim=4.5552 | A_exp=13.08 dB A_sim= 13.03 dB
freq_03 | f=    0.4 kHz | Vout_exp= 4.56 V2_sim=4.5556 | A_exp=13.01 dB A_sim= 13.03 dB
freq_04 | f=    0.7 kHz | Vout_exp= 4.60 V2_sim=4.5556 | A_exp=13.08 dB A_sim= 13.03 dB
freq_05 | f=    1.4 kHz | Vout_exp= 4.60 V2_sim=4.5556 | A_exp=13.08 dB A_sim= 13.03 dB
freq_06 | f=    2.7 kHz | Vout_exp= 4.60 V2_sim=4.5555 | A_exp=13.08 dB A_sim= 13.03 dB
freq_07 | f=    5.2 kHz | Vout_exp= 4.60 V2_sim=4.5552 | A_exp=13.08 dB A_sim= 13.03 dB
freq_08 | f=   10.0 kHz | Vout_exp= 4.60 V2_sim=4.5547 | A_exp=13.08 dB A_sim= 13.02 dB
freq_09 | f=   19.3 kHz | Vout_exp= 4.60 V2_sim=4.5528 | A_exp=13.08 dB A_sim= 13.02 dB
freq_10 | f=   37.3 kHz | Vout_exp= 4.60 V2_sim=4.5455 | A_exp=13.08 dB A_sim= 13.01 dB
freq_11 | f=   72.0 kHz | Vout_exp= 4.56 V2_sim=4.5197 | A_exp=13.01 dB A_sim= 12.96 dB
freq_12 | f=  138.9 kHz | Vout_exp= 4.48 V2_sim=4.4254 | A_exp=12.85 dB A_sim= 12.77 dB
freq_13 | f=  268.3 kHz | Vout_exp= 4.12 V2_sim=4.1087 | A_exp=12.13 dB A_sim= 12.12 dB
freq_14 | f=  517.9 kHz | Vout_exp= 3.16 V2_sim=3.2792 | A_exp= 9.82 dB A_sim= 10.16 dB
freq_15 | f= 1000.0 kHz | Vout_exp= 1.68 V2_sim=2.0390 | A_exp= 4.33 dB A_sim=  6.03 dB"""


def parse_freq_results(text: str) -> pd.DataFrame:
  rows = []
  pattern = re.compile(
      r"(\w+)\s*\|\s*f=\s*([0-9.]+)\s*kHz\s*\|\s*Vout_exp=\s*([0-9.]+)\s+V2_sim=\s*([0-9.]+)\s*\|\s*A_exp=\s*([0-9.]+)\s*dB\s+A_sim=\s*([0-9.]+)\s*dB"
  )
  for line in text.strip().splitlines():
    match = pattern.match(line.strip())
    if match is None:
      raise ValueError(f"Riga non riconosciuta: {line}")
    rows.append({
        "caso": match.group(1),
        "f_hz": float(match.group(2)) * 1e3,
        "vout_exp": float(match.group(3)),
        "v2_sim": float(match.group(4)),
        "a_exp_db": float(match.group(5)),
        "a_sim_db": float(match.group(6)),
    })
  return pd.DataFrame(rows)


plot_typo.setup_academic_style(textsize=11)
df = parse_freq_results(RAW_DATA)

# Convenzione: sigma_r = 0.1/sqrt(6) div (distribuzione triangolare), con fattore sqrt(2) per misura di ampiezza
# Errore di scala escluso in questa fase; V/div uscita = 1.0 V
sigma_r_div = 0.1 / np.sqrt(6.0)
v_div_out = 1.0
err_vout = np.sqrt(2.0) * sigma_r_div * v_div_out
k_db = 20.0 / np.log(10.0)
err_mag = k_db * (err_vout / df["vout_exp"])
residui_bode = df["a_exp_db"] - df["a_sim_db"]

fig = plt.figure(figsize=(16, 10))
gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
gs.update(hspace=0.0)

ax_main = fig.add_subplot(gs[0, 0])
ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

ax_main.plot(
    df["f_hz"],
    df["a_sim_db"],
    color="#1f77b4",
    lw=1.4,
    label=r"Simulazione ($\mathrm{OpAmp3}$, $\mathrm{PM}=65^\circ$)",
    zorder=2,
)
ax_main.errorbar(
    df["f_hz"],
    df["a_exp_db"],
    yerr=err_mag,
    fmt="o",
    markersize=3.0,
    color="black",
    ecolor="black",
    elinewidth=0.8,
    capsize=1.6,
    capthick=0.8,
    label=r"Dati misurati",
    zorder=3,
)

ax_res.errorbar(
    df["f_hz"],
    residui_bode,
    yerr=err_mag,
    fmt="o",
    markersize=3.0,
    color="black",
    ecolor="black",
    elinewidth=0.8,
    capsize=1.6,
    capthick=0.8,
    zorder=3,
)
ax_res.axhline(0.0, color="red", ls="--", lw=1.1, zorder=2)

plot_typo.apply_academic_ticks_and_grid(ax_main, scale_x="log", scale_y="linear")
plot_typo.apply_academic_ticks_and_grid(ax_res, scale_x="log", scale_y="linear")
ax_main.tick_params(axis="x", labelbottom=False)

max_dev = np.max(np.abs(residui_bode) + err_mag)
ax_res.set_ylim(-1.35 * max_dev, 1.35 * max_dev)
ax_res.yaxis.set_major_locator(
    ticker.MaxNLocator(nbins=3, symmetric=True, prune="both")
)

ax_main.set_ylabel(r"Ampiezza $[\mathrm{dB}]$")
ax_res.set_xlabel(r"Frequenza $[\mathrm{Hz}]$")
ax_res.set_ylabel(r"Residui $[\mathrm{dB}]$")

ax_main.legend(
    loc="lower left",
    frameon=True,
    fancybox=False,
    facecolor="white",
    edgecolor="black",
    framealpha=1.0,
    borderpad=0.4,
    handlelength=1.4,
)
fig.tight_layout(pad=0.25)
fig.savefig(
    "amplificatore_invertente_freq_sim_vs_exp.pdf", dpi=300, bbox_inches="tight"
)
plt.show()