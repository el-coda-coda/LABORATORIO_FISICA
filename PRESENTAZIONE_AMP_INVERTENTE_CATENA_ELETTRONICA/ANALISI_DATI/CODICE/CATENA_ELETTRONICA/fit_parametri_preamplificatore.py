from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from LabPhysicsTools import plot_typo
from componenti_catena import get_component_params
from waveform_sync_plot import DEFAULT_BASE_DIR, create_styled_figure


def _exp_decay(t: np.ndarray, v_base: float, amp: float, tau_f: float) -> np.ndarray:
  """Modello esponenziale di scarica del preamplificatore (t riferito a t0)."""
  return v_base + amp * np.exp(-t / tau_f)


def _measure_risetime_10_90(
    t: np.ndarray, v: np.ndarray, v_base: float, v_peak: float, t_peak: float
) -> tuple[float, float]:
  """Calcola il tempo di salita 10%-90% sul fronte principale e il polo alto f_H."""
  dv = v_peak - v_base
  if dv <= 0:
    return float("nan"), float("nan")

  mask_rise = t <= t_peak
  t_r = t[mask_rise]
  v_r = v[mask_rise]
  if len(t_r) < 4:
    return float("nan"), float("nan")

  v10 = v_base + 0.10 * dv
  v90 = v_base + 0.90 * dv

  # Cerca l'ultimo attraversamento del 10% e il primo del 90% prima del picco
  idx10 = np.flatnonzero((v_r[:-1] <= v10) & (v_r[1:] > v10))
  idx90 = np.flatnonzero((v_r[:-1] <= v90) & (v_r[1:] > v90))
  if len(idx10) == 0 or len(idx90) == 0:
    return float("nan"), float("nan")

  i10 = int(idx10[-1])
  i90 = int(idx90[0])
  t10 = t_r[i10] + (v10 - v_r[i10]) / max(v_r[i10 + 1] - v_r[i10], 1e-15) * (
      t_r[i10 + 1] - t_r[i10]
  )
  t90 = t_r[i90] + (v90 - v_r[i90]) / max(v_r[i90 + 1] - v_r[i90], 1e-15) * (
      t_r[i90 + 1] - t_r[i90]
  )

  tr_10_90 = float(t90 - t10)
  f_high = float(0.35 / tr_10_90) if tr_10_90 > 0 else float("nan")
  return tr_10_90, f_high


def _estimate_noise_sigma(
    noise_csv: Path | None,
    col_candidates: tuple[str, ...] = ("CH2_V", "CH2", "V_out"),
    n_avg: int = 1,
    use_mad: bool = False,
) -> tuple[float | None, str]:
  """Stima l'errore verticale sigma_V da un file AC di rumore, scalato per sqrt(n_avg)."""
  if noise_csv is None or not noise_csv.exists():
    return None, "file rumore AC non trovato"

  df_n = pd.read_csv(noise_csv)
  selected_col: str | None = None
  for col in col_candidates:
    if col in df_n.columns:
      selected_col = col
      break
  if selected_col is None:
    num_cols = list(df_n.select_dtypes(include=[np.number]).columns)
    # Esclude tipicamente la prima colonna temporale se ci sono piu colonne
    if len(num_cols) >= 2:
      selected_col = num_cols[1]
    elif len(num_cols) == 1:
      selected_col = num_cols[0]
    else:
      return None, f"nessuna colonna numerica in {noise_csv.name}"

  vals = pd.to_numeric(df_n[selected_col], errors="coerce").dropna().to_numpy(dtype=float)
  if len(vals) < 10:
    return None, f"pochi campioni validi in {noise_csv.name}"

  if use_mad:
    med = float(np.median(vals))
    sigma_sample = float(1.4826 * np.median(np.abs(vals - med)))
    metric_name = "MAD"
  else:
    sigma_sample = float(np.std(vals, ddof=1))
    metric_name = "std"

  n_eff = max(int(n_avg), 1)
  sigma_scaled = sigma_sample / np.sqrt(n_eff)
  src_desc = (
      f"{noise_csv.name}:{selected_col} ({metric_name}_sample={sigma_sample*1e3:.3f} mV, "
      f"N_avg={n_eff} -> {sigma_scaled*1e3:.3f} mV)"
  )
  return sigma_scaled, src_desc


def analyze_trace(
    t: np.ndarray,
    v_out: np.ndarray,
    v_in: np.ndarray | None,
    c_test: float,
    label: str,
    sigma_override: float | None = None,
    sigma_source: str = "baseline pre-trigger",
    min_sigma_fallback: float = 1e-4,
    tail_guard_s: float = 2.0e-6,
    fit_end_s: float | None = None,
) -> dict[str, object]:
  """Estrae baseline, picco, rise time, tau_f, polo dominante, Cf e chi2 ridotto."""
  valid = np.isfinite(t) & np.isfinite(v_out)
  t = t[valid]
  v_out = v_out[valid]
  if v_in is not None:
    v_in = v_in[valid]

  # 1. Stima baseline pre-trigger (t < -1 us) e rumore sigma_base
  pre_mask = t < -1.0e-6
  if np.sum(pre_mask) >= 10:
    v_base = float(np.mean(v_out[pre_mask]))
    sigma_base = float(np.std(v_out[pre_mask], ddof=1))
  else:
    n_pre = max(10, int(0.05 * len(t)))
    v_base = float(np.mean(v_out[:n_pre]))
    sigma_base = float(np.std(v_out[:n_pre], ddof=1))

  # Errore puntuale per il fit e il chi quadro: usa sigma_override se valido,
  # altrimenti sigma_base, con fallback minimo per tracce prive di rumore (es. sim).
  if sigma_override is not None and np.isfinite(sigma_override) and sigma_override > 0:
    sigma_fit = float(sigma_override)
    sigma_used_desc = sigma_source
  elif np.isfinite(sigma_base) and sigma_base > min_sigma_fallback:
    sigma_fit = float(sigma_base)
    sigma_used_desc = "baseline pre-trigger"
  else:
    sigma_fit = float(min_sigma_fallback)
    sigma_used_desc = f"fallback minimo ({min_sigma_fallback*1e3:.3f} mV)"

  # 2. Ricerca del picco
  idx_peak = int(np.argmax(v_out))
  t_peak = float(t[idx_peak])
  v_peak = float(v_out[idx_peak])
  dv_out = v_peak - v_base

  # Ampiezza impulso in ingresso (se disponibile)
  dv_in = float("nan")
  if v_in is not None and np.any(np.isfinite(v_in)):
    vin_base = float(np.nanmean(v_in[pre_mask])) if np.any(pre_mask) else 0.0
    dv_in = float(np.nanmin(v_in) - vin_base)

  # 3. Tempo di salita 10%-90% e polo ad alta frequenza
  tr_10_90, f_high = _measure_risetime_10_90(t, v_out, v_base, v_peak, t_peak)

  # 4. Fit esponenziale sulla coda di scarica (t >= t_peak + tail_guard_s)
  t_fit_start = t_peak + tail_guard_s
  t_fit_stop = float(t[-1]) if fit_end_s is None else min(float(t[-1]), fit_end_s)
  fit_mask = (t >= t_fit_start) & (t <= t_fit_stop)

  t_fit = t[fit_mask]
  v_fit = v_out[fit_mask]
  t0 = float(t_fit[0])
  dt_fit = t_fit - t0

  amp0 = max(float(v_fit[0] - v_base), 1e-3)
  tau0 = 100.0e-6

  popt, pcov = curve_fit(
      _exp_decay,
      dt_fit,
      v_fit,
      p0=[v_base, amp0, tau0],
      sigma=np.full_like(v_fit, sigma_fit),
      absolute_sigma=True,
      bounds=([-1.0, 0.0, 1e-7], [1.0, 10.0, 1e-1]),
      maxfev=10000,
  )
  perr = np.sqrt(np.diag(pcov))

  v_base_fit, amp_fit, tau_f = [float(x) for x in popt]
  err_vbase, err_amp, err_tau = [float(x) for x in perr]

  # 5. Calcolo polo dominante f_p = 1 / (2 * pi * tau_f)
  f_pole = 1.0 / (2.0 * np.pi * tau_f)
  err_f_pole = f_pole * (err_tau / tau_f)

  # 6. Stima di Cf effettivo (corretto per il deficit balistico exp(-t_peak/tau_f))
  c_f_eff = float("nan")
  if np.isfinite(dv_in) and dv_out > 0:
    ballistic_corr = float(np.exp(-max(t_peak, 0.0) / tau_f))
    c_f_eff = c_test * (abs(dv_in) / dv_out) * ballistic_corr

  # Diagnostica bonta del fit con sigma_fit esplicito
  v_model = _exp_decay(dt_fit, v_base_fit, amp_fit, tau_f)
  res = v_fit - v_model
  dof = max(len(v_fit) - len(popt), 1)
  chi2_val = float(np.sum((res / sigma_fit) ** 2))
  chi2_red = float(chi2_val / dof)
  rms_mv = float(np.sqrt(np.mean(res**2)) * 1e3)

  return {
      "label": label,
      "v_base_mv": v_base * 1e3,
      "sigma_base_mv": sigma_base * 1e3,
      "sigma_fit_mv": sigma_fit * 1e3,
      "sigma_used_desc": sigma_used_desc,
      "t_peak_us": t_peak * 1e6,
      "dv_out_mv": dv_out * 1e3,
      "dv_in_mv": dv_in * 1e3,
      "tr_10_90_ns": tr_10_90 * 1e9,
      "f_high_mhz": f_high / 1e6,
      "v_base_fit_mv": v_base_fit * 1e3,
      "err_vbase_mv": err_vbase * 1e3,
      "amp_fit_mv": amp_fit * 1e3,
      "err_amp_mv": err_amp * 1e3,
      "tau_f_us": tau_f * 1e6,
      "err_tau_us": err_tau * 1e6,
      "f_pole_khz": f_pole / 1e3,
      "err_f_pole_khz": err_f_pole / 1e3,
      "c_f_eff_pf": c_f_eff * 1e12,
      "chi2_val": chi2_val,
      "dof": dof,
      "chi2_red": chi2_red,
      "rms_mv": rms_mv,
      "t_fit": t_fit,
      "v_fit": v_fit,
      "v_model": v_model,
      "res_mv": res * 1e3,
  }


def _resolve_noise_csv(script_dir: Path) -> Path | None:
  """Cerca il CSV di rumore AC nei percorsi piu probabili."""
  candidates = [
      DEFAULT_BASE_DIR / "MISURE_UTILI_CATENA/rumore_catena/waveforms.csv",
      script_dir / "waveforms.csv",
      Path("waveforms.csv"),
  ]
  for cand in candidates:
    if cand.exists():
      return cand
  return None


def main() -> None:
  script_dir = Path(__file__).resolve().parent
  sim_root = DEFAULT_BASE_DIR / "ANALISI_DATI/SIMULAZIONI"
  out_img_dir = DEFAULT_BASE_DIR / "PRESENTAZIONE/IMMAGINI"
  out_img_dir.mkdir(parents=True, exist_ok=True)

  # Imposta N_AVG_EXP = 1 se la traccia sperimentale fittata e in SAMPLE,
  # oppure 16 se e mediata su 16 acquisizioni.
  n_avg_exp = 16
  use_mad_for_noise = False

  sync_csv = (
      sim_root / "sim_preamplificatore/waveforms_synced/impulso_T5us_sync.csv"
  )
  if not sync_csv.exists():
    raise FileNotFoundError(
        f"File sincronizzato non trovato: {sync_csv}\n"
        "Esegui prima sync_preamplificatore.py per generarlo."
    )

  noise_csv = _resolve_noise_csv(script_dir)
  sigma_exp_from_noise, noise_desc = _estimate_noise_sigma(
      noise_csv=noise_csv,
      col_candidates=("CH2_V", "CH2", "V_out"),
      n_avg=n_avg_exp,
      use_mad=use_mad_for_noise,
  )

  # Recupera Ctest e valori nominali Rf, Cf da componenti_catena.py
  comp = get_component_params("preamplificatore")
  c_test = float(comp.get("Ctest", comp.get("Cinj", 10.0e-12)))
  r_f_nom = float(comp.get("Rf", comp.get("Rpre", float("nan"))))
  c_f_nom = float(comp.get("Cf", comp.get("Cpre", float("nan"))))
  tau_nom_us = (
      r_f_nom * c_f_nom * 1e6
      if np.isfinite(r_f_nom) and np.isfinite(c_f_nom)
      else float("nan")
  )
  f_pole_nom_khz = (
      1.0 / (2.0 * np.pi * r_f_nom * c_f_nom) / 1e3
      if np.isfinite(tau_nom_us)
      else float("nan")
  )

  df = pd.read_csv(sync_csv)
  t_s = df["time_s"].to_numpy(dtype=float)

  results: list[dict[str, object]] = []
  if "CH2_exp_V" in df.columns:
    v_in_exp = df["CH1_exp_V"].to_numpy(dtype=float) if "CH1_exp_V" in df.columns else None
    results.append(
        analyze_trace(
            t=t_s,
            v_out=df["CH2_exp_V"].to_numpy(dtype=float),
            v_in=v_in_exp,
            c_test=c_test,
            label="Sperimentale (CH2)",
            sigma_override=sigma_exp_from_noise,
            sigma_source=noise_desc,
            tail_guard_s=2.5e-6,
        )
    )

  if "CH2_sim_V" in df.columns:
    v_in_sim = df["CH1_sim_V"].to_numpy(dtype=float) if "CH1_sim_V" in df.columns else None
    results.append(
        analyze_trace(
            t=t_s,
            v_out=df["CH2_sim_V"].to_numpy(dtype=float),
            v_in=v_in_sim,
            c_test=c_test,
            label="Simulazione LTspice",
            sigma_override=None,
            sigma_source="fallback minimo (sim)",
            min_sigma_fallback=1e-4,
            tail_guard_s=2.5e-6,
        )
    )

  # --- Stampa tabella riassuntiva ---
  print("\n" + "=" * 78)
  print("ESTRAZIONE PARAMETRI PREAMPLIFICATORE DI CARICA (FIT CODA ESPONENZIALE)")
  print(f"Stima errore AC     : {noise_desc}")
  if np.isfinite(tau_nom_us):
    print(
        f"Valori nominali circuito : Rf={r_f_nom*1e-3:.2f} kOhm, "
        f"Cf={c_f_nom*1e12:.2f} pF -> tau_nom={tau_nom_us:.2f} us "
        f"(f_p={f_pole_nom_khz:.3f} kHz)"
    )
  print("-" * 78)
  for r in results:
    print(f"[{r['label']}]")
    print(
        f"  Baseline pre-trig   : {r['v_base_mv']:+.2f} mV (std pre-trig = {r['sigma_base_mv']:.2f} mV)"
    )
    print(
        f"  Errore sigma_V fit  : {r['sigma_fit_mv']:.4f} mV ({r['sigma_used_desc']})"
    )
    print(
        f"  Picco impulso       : dV_out = {r['dv_out_mv']:.2f} mV @ t = {r['t_peak_us']:.2f} us "
        f"(dV_in = {r['dv_in_mv']:.1f} mV)"
    )
    print(
        f"  Salita 10%-90%      : t_r = {r['tr_10_90_ns']:.1f} ns -> polo alto f_H ~ {r['f_high_mhz']:.2f} MHz"
    )
    print(
        f"  Costante di scarica : tau_f = {r['tau_f_us']:.3f} +/- {r['err_tau_us']:.3f} us"
    )
    print(
        f"  Polo dominante      : f_p   = {r['f_pole_khz']:.4f} +/- {r['err_f_pole_khz']:.4f} kHz"
    )
    if np.isfinite(float(r["c_f_eff_pf"])):
      print(
          f"  Cf efficace (stim.) : {r['c_f_eff_pf']:.2f} pF (assumendo Ctest = {c_test*1e12:.2f} pF)"
      )
    print(
        f"  Qualita fit coda    : RMS = {r['rms_mv']:.3f} mV | chi2 = {r['chi2_val']:.1f} "
        f"(dof={r['dof']}) -> chi2_rid = {r['chi2_red']:.2f}"
    )
    print("-" * 78)
  print("=" * 78)

  # --- Grafico Fit + Residui ---
  fig = plt.figure(figsize=(9.2, 6.2))
  gs = fig.add_gridspec(2, 1, height_ratios=[2.4, 1.0], hspace=0.12)
  ax_main = fig.add_subplot(gs[0])
  ax_res = fig.add_subplot(gs[1], sharex=ax_main)

  colors = {"Sperimentale (CH2)": "#2ca02c", "Simulazione LTspice": "#1f77b4"}
  fit_colors = {"Sperimentale (CH2)": "#d62728", "Simulazione LTspice": "#ff7f0e"}

  for r in results:
    lbl = str(r["label"])
    col = colors.get(lbl, "#333333")
    fcol = fit_colors.get(lbl, "#d62728")
    t_us = np.asarray(r["t_fit"], dtype=float) * 1e6
    v_mv = np.asarray(r["v_fit"], dtype=float) * 1e3
    vm_mv = np.asarray(r["v_model"], dtype=float) * 1e3
    res_mv = np.asarray(r["res_mv"], dtype=float)

    ax_main.plot(t_us, v_mv, ".", ms=2.2, alpha=0.55, color=col, label=f"{lbl} (dati)")
    ax_main.plot(
        t_us,
        vm_mv,
        "-",
        lw=2.0,
        color=fcol,
        label=(
            f"Fit {lbl}: $\\tau_f = {r['tau_f_us']:.2f}\\,\\mu\\mathrm{{s}}$ "
            f"($f_p = {r['f_pole_khz']:.2f}\\,\\mathrm{{kHz}}$)"
        ),
    )
    ax_res.plot(t_us, res_mv, ".", ms=2.0, alpha=0.7, color=fcol, label=lbl)

  ax_main.set_ylabel(r"$V_{\mathrm{out}}$ [mV]")
  ax_main.grid(True, alpha=0.3)
  ax_main.legend(loc="upper right", fontsize=8.5)
  plt.setp(ax_main.get_xticklabels(), visible=False)

  ax_res.axhline(0.0, color="#111111", lw=1.0, ls="--")
  ax_res.set_xlabel(r"Tempo $t$ [$\mu$s]")
  ax_res.set_ylabel(r"Residui [mV]")
  ax_res.grid(True, alpha=0.3)
  ax_res.legend(loc="upper right", fontsize=8.0)

  out_pdf = out_img_dir / "preamp_fit_tau_polo.pdf"
  fig.savefig(out_pdf, bbox_inches="tight")
  print(f"[OK] Grafico fit salvato in: {out_pdf}")
  plt.show()


if __name__ == "__main__":
  main()