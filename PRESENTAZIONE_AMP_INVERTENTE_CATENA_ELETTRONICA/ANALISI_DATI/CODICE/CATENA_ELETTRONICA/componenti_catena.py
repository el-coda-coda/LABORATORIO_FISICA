from __future__ import annotations

from collections.abc import Iterable

CATENA_COMPLETA_BIAS_PARAMS: dict[str, float] = {
    "RG": 50.0,
    "Ccavo": 100.0e-12,
    "Rin": 67.243e3,
    "Rpre": 825.14e3,
    "Cpre": 180.0e-12,
    "Csh1": 152.0e-12,
    "Rsh1": 81.114e3,
    "Rpz": 968.5e3,
    "Rsh2": 81.097e3,
    "Csh2": 152.0e-12,
    "R1": 4.6359e3,
    "RF": 26.599e3,
    "RB": 148.600e3,
    "Cs1": 0.1e-6,
    "Cs2": 0.1e-6,
}

CATENA_COMPLETA_NO_BIAS_PARAMS: dict[str, float] = {
    "RG": 50.0,
    "Ccavo": 100.0e-12,
    "Rin": 67.243e3,
    "Rpre": 825.14e3,
    "Cpre": 180.0e-12,
    "Csh1": 152.0e-12,
    "Rsh1": 81.114e3,
    "Rpz": 968.5e3,
    "Rsh2": 81.097e3,
    "Csh2": 152.0e-12,
    "R1": 9.976e3,
    "RF": 99.09e3,
    "Cs1": 0.1e-6,
    "Cs2": 0.1e-6,
}

PREAMPLIFICATORE_PARAMS: dict[str, float] = {
    "RG": 50.0,
    "Ccavo": 100.0e-12,
    "Rin": 67.243e3,
    "Rpre": 825.14e3,
    "Cpre": 180.0e-12,
    "Cs1": 0.1e-6,
    "Cs2": 0.1e-6,
}

SHAPER_PARAMS: dict[str, float] = {
    "RG": 50.0,
    "Ccavo": 100.0e-12,
    "Csh1": 152.0e-12,
    "Rsh1": 81.114e3,
    "Rsh2": 81.097e3,
    "Csh2": 152.0e-12,
    "Cs1": 0.1e-6,
    "Cs2": 0.1e-6,
}

# Preamp + Pole-Zero + Shaper (shaper_compensato_2.asc)
SHAPER_COMPENSATO_PARAMS: dict[str, float] = {
    "RG": 50.0,
    "Ccavo": 100.0e-12,
    "Rin": 67.243e3,
    "Rpre": 825.14e3,
    "Cpre": 180.0e-12,
    "Csh1": 152.0e-12,
    "Rsh1": 81.114e3,
    "Rpz": 968.5e3,
    "Rsh2": 81.097e3,
    "Csh2": 152.0e-12,
    "Cs1": 0.1e-6,
    "Cs2": 0.1e-6,
}

_STAGE_MAP: dict[str, dict[str, float]] = {
    "catena_completa_no_bias": CATENA_COMPLETA_NO_BIAS_PARAMS,
    "catena_completa_bias": CATENA_COMPLETA_BIAS_PARAMS,
    "preamp": PREAMPLIFICATORE_PARAMS,
    "preamplificatore": PREAMPLIFICATORE_PARAMS,
    "shaper": SHAPER_PARAMS,
    "shaper_2": SHAPER_PARAMS,
    "shaper_compensato": SHAPER_COMPENSATO_PARAMS,
}


def get_component_params(
    stage: str,
    overrides: dict[str, float] | None = None,
    only_keys: Iterable[str] | None = None,
) -> dict[str, float]:
  """Restituisce i parametri dei componenti per lo stadio scelto."""
  key = stage.strip().lower()
  if key not in _STAGE_MAP:
    raise KeyError(
        f"Stadio '{stage}' non riconosciuto. Disponibili: {sorted(_STAGE_MAP)}"
    )

  params = dict(_STAGE_MAP[key])
  if overrides:
    params.update(overrides)
  if only_keys is not None:
    allowed = set(only_keys)
    params = {k: v for k, v in params.items() if k in allowed}
  return params


"""
### 2. Come usarlo nei singoli script (es. `sync_shaper_compensato.py` e `sync_preamplificatore.py`)

Negli script restano locali **solo** le impostazioni di tensione/segnale/tempi, mentre i componenti arrivano da `componenti_catena.py`[cite: 11, 18]:

```python
from componenti_catena import get_component_params

# --- Impostazioni locali di segnale, tensioni e tempi (restano nel singolo file) ---
v_sq_amp = 1.0
freq_hz = 100.0
t_period = 1.0 / freq_hz
t_pulse = 0.5 * t_period
t_delay = 50.0e-6
t_rise = 5.0e-9
t_stop = 300.0e-6
dt_max = 50.0e-9

sources = {
    "VG": (
        f"PULSE(0 {v_sq_amp:g} {t_delay:g} {t_rise:g} {t_rise:g} "
        f"{t_pulse:g} {t_period:g})"
    ),
    "V+": 14.999,
    "V-": -15.005,
}

# --- Impostazioni componenti lette dal modulo esterno ---
circuit_params = get_component_params("shaper_compensato")
```[cite: 11, 18]

Se in un singolo esperimento vuoi testare un valore diverso di un componente (ad esempio `Cpre = 180.0e-12` sul preamplificatore) senza modificare il file comune, puoi farlo con `overrides`:

```python
circuit_params = get_component_params(
    "preamplificatore",
    overrides={"Cpre": 180.0e-12},
)
```[cite: 3, 11]

**Verifica:** importa `get_component_params` in uno script, stampa `get_component_params("shaper_compensato")` e controlla che contenga `Rpz` ma non `Rpre` o `RF`, mentre `get_component_params("preamplificatore")` contenga solo i parametri del preamplificatore[cite: 3, 18].
"""