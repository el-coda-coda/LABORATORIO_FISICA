import re
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from LabPhysicsTools import plot_typo

RAW_VTC = """vtc_01  | t=[0, 0.004] s | Vin_exp= 0.2120 V1_sim= 0.2113 | Vout_exp= 0.9280 V2_sim= 0.9466
vtc_02  | t=[0, 0.004] s | Vin_exp= 1.7600 V1_sim= 1.7541 | Vout_exp= 7.6800 V2_sim= 7.8589
vtc_03  | t=[0, 0.004] s | Vin_exp= 3.2600 V1_sim= 3.2492 | Vout_exp=14.4000 V2_sim=14.5568
vtc_04  | t=[0, 0.004] s | Vin_exp= 4.8400 V1_sim= 4.8239 | Vout_exp=21.8000 V2_sim=21.6120
vtc_05  | t=[0, 0.004] s | Vin_exp= 6.4800 V1_sim= 6.4585 | Vout_exp=29.2000 V2_sim=28.9036
vtc_06  | t=[0, 0.004] s | Vin_exp= 0.9920 V1_sim= 0.9887 | Vout_exp= 4.4000 V2_sim= 4.4296
vtc_07  | t=[0, 0.004] s | Vin_exp= 2.5400 V1_sim= 2.5315 | Vout_exp=11.4000 V2_sim=11.3418
vtc_08  | t=[0, 0.004] s | Vin_exp= 4.2400 V1_sim= 4.2259 | Vout_exp=19.0000 V2_sim=18.9328
vtc_09  | t=[0, 0.004] s | Vin_exp= 5.8500 V1_sim= 5.8305 | Vout_exp=26.4000 V2_sim=26.1219
vtc_10  | t=[0, 0.004] s | Vin_exp= 3.9200 V1_sim= 3.9070 | Vout_exp=17.8000 V2_sim=17.5039
vtc_11  | t=[0, 0.004] s | Vin_exp= 5.5200 V1_sim= 5.5016 | Vout_exp=24.8000 V2_sim=24.6484
vtc_12  | t=[0, 0.004] s | Vin_exp= 7.3200 V1_sim= 7.2979 | Vout_exp=29.4000 V2_sim=28.9036
vtc_13  | t=[0, 0.004] s | Vin_exp= 7.8400 V1_sim= 7.8176 | Vout_exp=29.4000 V2_sim=28.9036
vtc_14  | t=[0, 0.004] s | Vin_exp=10.2000 V1_sim=10.1762 | Vout_exp=29.8000 V2_sim=28.9036
vtc_15  | t=[0, 0.004] s | Vin_exp= 1.0100 V1_sim= 1.0066 | Vout_exp= 4.5400 V2_sim= 4.5099"""

VDIV_OUT_MAP = {
    "vtc_01": 0.2,
    "vtc_02": 1.0,
    "vtc_03": 2.0,
    "vtc_04": 5.0,
    "vtc_05": 5.0,
    "vtc_06": 1.0,
    "vtc_07": 2.0,
    "vtc_08": 5.0,
    "vtc_09": 5.0,
    "vtc_10": 5.0,
    "vtc_11": 5.0,
    "vtc_12": 5.0,
    "vtc_13": 5.0,
    "vtc_14": 5.0,
    "vtc_15": 1.0,
}

VDIV_IN_MAP = {
    "vtc_01": 0.05,
    "vtc_02": 0.5,
    "vtc_03": 0.5,
    "vtc_04": 1.0,
    "vtc_05": 1.0,
    "vtc_06": 0.2,
    "vtc_07": 0.5,
    "vtc_08": 1.0,
    "vtc_09": 1.0,
    "vtc_10": 1.0,
    "vtc_11": 1.0,
    "vtc_12": 1.0,
    "vtc_13": 1.0,
    "vtc_14": 2.0,
    "vtc_15": 0.132,
}


def parse_vtc_results(text: str) -> pd.DataFrame:
  rows = []
  pattern = re.compile(
      r"(vtc_\d+)\s*\|\s*t=\[0,\s*0\.004\]\s*s\s*\|\s*Vin_exp=\s*([0-9.]+)\s+V1_sim=\s*([0-9.]+)\s*\|\s*Vout_exp=\s*([0-9.]+)\s+V2_sim=\s*([0-9.]+)"
  )
  for line in text.strip().splitlines():
    match = pattern.match(line.strip())
    if match is None:
      raise ValueError(f"Riga non riconosciuta: {line}")
    caso = match.group(1)
    rows.append({
        "caso": caso,
        "vin_exp": float(match.group(2)),
        "v1_sim": float(match.group(3)),
        "vout_exp": float(match.group(4)),
        "v2_sim": float(match.group(5)),
        "vdiv_out": VDIV_OUT_MAP[caso],
        "vdiv_in": VDIV_IN_MAP[caso],
    })
  return pd.DataFrame(rows).sort_values("v1_sim").reset_index(drop=True)


plot_typo.setup_academic_style(textsize=11)
df = parse_vtc_results(RAW_VTC)

# Convenzione: sigma_r = 0.04 div, con fattore sqrt(2) per misura di ampiezza (somma di 2 letture)
# Errore di scala escluso in questa fase
sigma_r_div = 0.1/np.sqrt(6.0)  # distribuzione angolare su 0.1 div
err_vout = np.sqrt(2.0) * sigma_r_div * df["vdiv_out"]
err_vin = np.sqrt(2.0) * sigma_r_div * df["vdiv_in"]  # V/div ingresso = 1 V/div (200mV/div)
residui_vtc = df["vout_exp"] - df["v2_sim"]

fig = plt.figure(figsize=(16, 10))
gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.0])
gs.update(hspace=0.0)

ax_main = fig.add_subplot(gs[0, 0])
ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)

ax_main.plot(
    df["v1_sim"],
    df["v2_sim"],
    color="#1f77b4",
    lw=1.4,
    label=r"Simulazione ($\mathrm{OpAmp3}$, $\mathrm{PM}=65^\circ$)",
    zorder=2,
)
ax_main.errorbar(
    df["vin_exp"],
    df["vout_exp"],
    yerr=err_vout,
    xerr=err_vin,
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
    df["vin_exp"],
    residui_vtc,
    yerr=err_vout,
    xerr=err_vin,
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

plot_typo.apply_academic_ticks_and_grid(ax_main, scale_x="linear", scale_y="linear")
plot_typo.apply_academic_ticks_and_grid(ax_res, scale_x="linear", scale_y="linear")
ax_main.tick_params(axis="x", labelbottom=False)

max_dev = np.max(np.abs(residui_vtc) + err_vout)
ax_res.set_ylim(-1.35 * max_dev, 1.35 * max_dev)
ax_res.yaxis.set_major_locator(
    ticker.MaxNLocator(nbins=3, symmetric=True, prune="both")
)

ax_main.set_ylabel(r"$V_{\mathrm{out,pp}}\ [\mathrm{V}]$")
ax_res.set_xlabel(r"$V_{\mathrm{in,pp}}\ [\mathrm{V}]$")
ax_res.set_ylabel(r"Residui $[\mathrm{V}]$")

ax_main.legend(
    loc="lower right",
    frameon=True,
    fancybox=False,
    facecolor="white",
    edgecolor="black",
    framealpha=1.0,
    borderpad=0.4,
    handlelength=1.4,
)
fig.tight_layout(pad=0.25)
fig.savefig("amplificatore_invertente_vtc_sim_vs_exp.pdf", dpi=300, bbox_inches="tight")
plt.show()