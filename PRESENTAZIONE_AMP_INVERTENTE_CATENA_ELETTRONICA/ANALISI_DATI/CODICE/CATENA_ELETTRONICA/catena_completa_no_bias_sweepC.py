from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np
from scipy.optimize import minimize

from componenti_catena import get_component_params
from waveform_sync_plot import (
    DEFAULT_BASE_DIR,
    SyncConfig,
    get_sim_timing_from_exp,
    get_time_limits,
    run_ltspice_circuit,
    synchronize_waveforms,
)

# Valori misurati netti e incertezze (in F) per eventuale regolarizzazione (0.0 = disattivata)
MEASURED_PRIORS: dict[str, tuple[float, float]] = {
    "Csh2": (152e-12, 12.44e-12),
    "Csh1": (152e-12, 12.44e-12),
    "Cpre": (180e-12, 12.52e-12),
}
PRIOR_WEIGHT = 0.5

# Numero di sigma consentiti attorno alla misura (1.0 = vincolo stretto entro +/- 1 sigma)
N_SIGMA_BOUNDS = 1.0

# Costruzione automatica dei bounds: {nome: (valore_iniziale, mu - N*sigma, mu + N*sigma)}
PARAM_SPECS: dict[str, tuple[float, float, float]] = {
    name: (mu, mu - N_SIGMA_BOUNDS * sig, mu + N_SIGMA_BOUNDS * sig)
    for name, (mu, sig) in MEASURED_PRIORS.items()
}


def log(msg: str) -> None:
  print(msg, flush=True)


@dataclass
class CircuitTarget:
  name: str
  component_key: str
  asc_name: str
  exp_csv: Path
  v_pulse_amp: float
  t_pulse: float
  t_rise: float
  t_period: float
  dt_max: float
  extra_sources: dict[str, float]
  exp_single_channel: str | None = None
  weight: float = 1.0


def _eval_single_target(
    item: dict[str, object], overrides: dict[str, float], n_call: int
) -> dict[str, float]:
  """Esegue LTspice, sincronizza con synchronize_waveforms e calcola i residui."""
  t_start = time.perf_counter()
  tgt: CircuitTarget = item["tgt"]  # type: ignore[assignment]
  circuit_params = get_component_params(tgt.component_key, overrides=overrides)

  log(f"  [Iter {n_call:3d} | {tgt.name:7s}] avvio LTspice + sync...")
  run_ltspice_circuit(
      asc_candidates=item["asc_candidates"],  # type: ignore[arg-type]
      run_name=f"opt_{tgt.name}",
      sources=item["sources"],  # type: ignore[arg-type]
      circuit_params=circuit_params,
      directives=item["directives"],  # type: ignore[arg-type]
      work_dir=item["work_dir"],  # type: ignore[arg-type]
      wave_csv=item["wave_csv"],  # type: ignore[arg-type]
  )
  synced_map, df_synced = synchronize_waveforms(
      {"sim": item["wave_csv"], "exp": tgt.exp_csv},  # type: ignore[dict-item]
      item["cfg"],  # type: ignore[arg-type]
  )

  t_s = df_synced["time_s"].to_numpy(dtype=float)
  x_min, x_max = get_time_limits(synced_map, target_name="exp", fallback_name="sim")
  mask = (t_s >= x_min) & (t_s <= x_max)

  v_exp = df_synced[item["out_exp_col"]].to_numpy(dtype=float)[mask]  # type: ignore[index]
  v_sim = df_synced["CH2_sim_V"].to_numpy(dtype=float)[mask]

  v_valid = v_exp[np.isfinite(v_exp)]
  vpp_v = max(float(np.ptp(v_valid)), 0.1) if len(v_valid) else 1.0

  # Stima della baseline pre-trigger (es. t < -1 us rispetto al fronte)
  pre_mask = (t_s >= x_min) & (t_s < -1.0e-6)
  if np.sum(pre_mask) >= 10:
    base_exp = float(np.nanmean(df_synced[item["out_exp_col"]].to_numpy(dtype=float)[pre_mask]))
    base_sim = float(np.nanmean(df_synced["CH2_sim_V"].to_numpy(dtype=float)[pre_mask]))
  else:
    base_exp, base_sim = 0.0, 0.0

  v_exp_corr = v_exp - base_exp
  v_sim_corr = v_sim - base_sim
  res_mv = (v_exp_corr - v_sim_corr) * 1e3
  res_mv = res_mv[np.isfinite(res_mv)]

  elapsed_s = time.perf_counter() - t_start

  if len(res_mv) == 0:
    log(f"  [Iter {n_call:3d} | {tgt.name:7s}] nessun campione valido in {elapsed_s:.2f}s")
    return {
        "rms_mv": 1e6,
        "mu_mv": float("nan"),
        "sigma_mv": float("nan"),
        "max_mv": float("nan"),
        "vpp_v": vpp_v,
        "norm_rms": 1e6,
        "sim_time_s": elapsed_s,
    }

  rms_mv = float(np.sqrt(np.mean(res_mv**2)))
  norm_rms = (rms_mv / (vpp_v * 1e3)) * 1e3
  log(
      f"  [Iter {n_call:3d} | {tgt.name:7s}] completato in {elapsed_s:.2f}s -> "
      f"RMS={rms_mv:.2f} mV (Vpp={vpp_v:.2f} V)"
  )

  return {
      "rms_mv": rms_mv,
      "mu_mv": float(np.mean(res_mv)),
      "sigma_mv": (
          float(np.std(res_mv, ddof=1)) if len(res_mv) > 1 else float("nan")
      ),
      "max_mv": float(np.max(np.abs(res_mv))),
      "vpp_v": vpp_v,
      "norm_rms": norm_rms,
      "sim_time_s": elapsed_s,
  }


def main() -> None:
  script_dir = Path(__file__).resolve().parent
  sim_root = DEFAULT_BASE_DIR / "ANALISI_DATI/SIMULAZIONI"
  base_work_dir = script_dir / "sim_batch_opt_congiunta"
  base_work_dir.mkdir(parents=True, exist_ok=True)

  targets = [
      CircuitTarget(
          name="no_bias",
          component_key="catena_completa_no_bias",
          asc_name="catena_completa_no_bias.asc",
          exp_csv=(
              DEFAULT_BASE_DIR
              / "MISURE_UTILI_CATENA/stadio_finale_campana_T10us_250Hz_medie/waveforms.csv"
          ),
          v_pulse_amp=-1.02,
          t_pulse=10.0e-6,
          t_rise=5.0e-9,
          t_period=5.0e-3,
          dt_max=25.0e-9,
          extra_sources={"V+": 15.039, "V-": -15.022},
          exp_single_channel=None,
          weight=1.0,
      ),
      CircuitTarget(
          name="bias",
          component_key="catena_completa_bias",
          asc_name="catena_completa_bias.asc",
          exp_csv=(
              DEFAULT_BASE_DIR
              / "MISURE_UTILI_CATENA/stadio_finale_biased_T5us_250Hz_medie/waveforms.csv"
          ),
          v_pulse_amp=-1.015,
          t_pulse=5.0e-6,
          t_rise=5.0e-9,
          t_period=5.0e-3,
          dt_max=25.0e-9,
          extra_sources={"V+": 15.039, "V-": -15.022, "Vref": 5.0264},
          exp_single_channel=None,
          weight=1.0,
      ),
  ]

  prepared_targets: list[dict[str, object]] = []
  for tgt in targets:
    if not tgt.exp_csv.exists():
      raise FileNotFoundError(
          f"[{tgt.name}] File sperimentale non trovato: {tgt.exp_csv}"
      )

    t_delay, t_stop = get_sim_timing_from_exp(
        exp_csv=tgt.exp_csv,
        channel_trig=tgt.exp_single_channel or "CH1",
        slope="rising" if tgt.exp_single_channel is not None else "falling",
        default_delay=10.0e-6,
        default_stop=140.0e-6,
    )

    sources: dict[str, str | float] = {
        "VG": (
            f"PULSE(0 {tgt.v_pulse_amp:g} {t_delay:g} {tgt.t_rise:g} {tgt.t_rise:g} "
            f"{tgt.t_pulse:g} {tgt.t_period:g})"
        ),
        **tgt.extra_sources,
    }

    directives = (
        f"\nTEXT -336 220 Left 2 !.options plotwinsize=0\n"
        f"TEXT -336 250 Left 2 !.save V(CH1) V(CH2)\n"
        f"TEXT -336 280 Left 2 !.tran 0 {t_stop:.6e} 0 {tgt.dt_max:.6e}\n"
    )

    if tgt.exp_single_channel is not None:
      cfg = SyncConfig(
          enabled=True,
          ref_name="sim",
          channel_ref="CH2",
          channel_sync={"sim": "CH2", "exp": tgt.exp_single_channel},
          slope="rising",
          level=None,
          anchor_sync="nearest",
      )
      out_exp_col = f"{tgt.exp_single_channel.upper()}_exp_V"
    else:
      cfg = SyncConfig(
          enabled=True,
          ref_name="sim",
          channel_ref="CH1",
          channel_sync="CH1",
          slope="falling",
          level=None,
          anchor_sync="nearest",
      )
      out_exp_col = "CH2_exp_V"

    wdir = base_work_dir / tgt.name
    wdir.mkdir(parents=True, exist_ok=True)
    asc_candidates = [
        sim_root / tgt.asc_name,
        script_dir / tgt.asc_name,
        DEFAULT_BASE_DIR / tgt.asc_name,
    ]

    prepared_targets.append({
        "tgt": tgt,
        "sources": sources,
        "directives": directives,
        "cfg": cfg,
        "out_exp_col": out_exp_col,
        "work_dir": wdir,
        "wave_csv": wdir / "opt_current_waveform.csv",
        "asc_candidates": asc_candidates,
    })

  param_names = list(PARAM_SPECS.keys())
  p0 = np.array([PARAM_SPECS[k][0] for k in param_names], dtype=float)
  p_min = np.array([PARAM_SPECS[k][1] for k in param_names], dtype=float)
  p_max = np.array([PARAM_SPECS[k][2] for k in param_names], dtype=float)

  def to_norm(p: np.ndarray) -> np.ndarray:
    return (p - p_min) / (p_max - p_min)

  def from_norm(u: np.ndarray) -> np.ndarray:
    return p_min + np.clip(u, 0.0, 1.0) * (p_max - p_min)

  cache: dict[tuple[float, ...], tuple[float, dict[str, dict[str, float]]]] = {}
  eval_counter = {"n": 0}
  best_record: dict[str, object] = {
      "loss": float("inf"),
      "params": p0.copy(),
      "details": {},
  }
  t0_wall = time.perf_counter()
  total_w = sum(tgt.weight for tgt in targets)

  def evaluate_joint(u: np.ndarray) -> float:
    if np.any(u < 0.0) or np.any(u > 1.0):
      penalty = 1e3 * float(
          np.sum(np.maximum(0.0, -u) ** 2 + np.maximum(0.0, u - 1.0) ** 2)
      )
      u_clipped = np.clip(u, 0.0, 1.0)
    else:
      penalty = 0.0
      u_clipped = u

    p_vec = from_norm(u_clipped)
    key = tuple(np.round(p_vec, 18))
    if key in cache:
      return cache[key][0] + penalty

    overrides = {name: float(val) for name, val in zip(param_names, p_vec)}
    eval_counter["n"] += 1
    n_call = eval_counter["n"]

    weighted_sq = 0.0
    details: dict[str, dict[str, float]] = {}

    for item in prepared_targets:
      tgt: CircuitTarget = item["tgt"]  # type: ignore[assignment]
      res = _eval_single_target(item, overrides, n_call)
      details[tgt.name] = res
      weighted_sq += tgt.weight * (res["norm_rms"] ** 2)

    loss = float(np.sqrt(weighted_sq / total_w))

    if PRIOR_WEIGHT > 0.0:
      prior_pen = 0.0
      for name, val in overrides.items():
        if name in MEASURED_PRIORS:
          mu_p, sig_p = MEASURED_PRIORS[name]
          prior_pen += ((val - mu_p) / sig_p) ** 2
      loss += PRIOR_WEIGHT * prior_pen

    cache[key] = (loss, details)

    if loss < float(best_record["loss"]):
      best_record["loss"] = loss
      best_record["params"] = p_vec.copy()
      best_record["details"] = details
      params_str = ", ".join(f"{k}={v:.4g}" for k, v in overrides.items())
      rms_str = " | ".join(
          f"{k}: {d['rms_mv']:.2f} mV ({d['sim_time_s']:.2f}s)"
          for k, d in details.items()
      )
      log(
          f"[Iter {n_call:3d} | {time.perf_counter() - t0_wall:5.1f}s] "
          f"BEST loss={loss:.3f} ({rms_str}) -> {params_str}"
      )
    else:
      log(
          f"[Iter {n_call:3d} | {time.perf_counter() - t0_wall:5.1f}s] "
          f"loss={loss:.3f} (best: {float(best_record['loss']):.3f})"
      )

    return loss + penalty

  log("Avvio ottimizzazione congiunta sequenziale (no_bias + bias) su: " + ", ".join(param_names))
  u0 = to_norm(p0)
  init_simplex = np.vstack(
      [u0]
      + [
          np.clip(u0 + 0.12 * np.eye(len(u0))[i], 0.0, 1.0)
          for i in range(len(u0))
      ]
  )

  res_opt = minimize(
      evaluate_joint,
      u0,
      method="Nelder-Mead",
      options={
          "initial_simplex": init_simplex,
          "maxiter": 140,
          "xatol": 1e-3,
          "fatol": 0.03,
          "disp": False,
      },
  )

  best_p = np.asarray(best_record["params"], dtype=float)
  best_details: dict[str, dict[str, float]] = best_record["details"]  # type: ignore[assignment]

  log("\n" + "=" * 74)
  log("OTTIMIZZAZIONE CONGIUNTA COMPLETATA")
  log(f"Valutazioni doppie eseguite  : {eval_counter['n']} ({res_opt.message})")
  log(f"Tempo totale                 : {time.perf_counter() - t0_wall:.1f} s")
  log(f"Loss normalizzata combinata  : {float(best_record['loss']):.3f} (per mille Vpp)")
  log("-" * 74)
  for cname, d in best_details.items():
    log(
        f"[{cname:7s}] Vpp={d['vpp_v']:.2f} V | "
        f"RMS={d['rms_mv']:.3f} mV | "
        f"mu={d['mu_mv']:+.2f} mV | "
        f"sigma={d['sigma_mv']:.2f} mV | "
        f"max|res|={d['max_mv']:.2f} mV"
    )
  log("-" * 74)
  for name, val in zip(param_names, best_p):
    if name in MEASURED_PRIORS:
      mu_p, sig_p = MEASURED_PRIORS[name]
      pull = (val - mu_p) / sig_p
      log(
          f"  {name:5s}: {val*1e12:6.2f} pF  "
          f"(misurato: {mu_p*1e12:6.2f} +/- {sig_p*1e12:5.2f} pF | pull: {pull:+.2f} sigma)"
      )
    else:
      log(f"  {name:5s}: {val:.6g}")
  log("-" * 74)
  overrides_dict_str = ", ".join(
      f'"{k}": {val:.6g}' for k, val in zip(param_names, best_p)
  )
  log(f"overrides={{{overrides_dict_str}}}")
  log("=" * 74)


if __name__ == "__main__":
  main()