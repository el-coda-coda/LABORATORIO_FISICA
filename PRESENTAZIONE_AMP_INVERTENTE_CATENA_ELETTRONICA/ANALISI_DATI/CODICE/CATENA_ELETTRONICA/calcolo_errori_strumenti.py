from dataclasses import dataclass
import math
from typing import Literal

Instrument = Literal["U1232A", "MTX3292", "MTX3293"]
Quantity = Literal["VDC", "IDC", "R", "C"]


@dataclass(frozen=True)
class RangeSpec:
  full_scale: float  # in unità SI base (V, A, Ohm, F)
  resolution: float  # valore di 1 digit (LSB) in unità SI base
  pct_reading: float  # percentuale della lettura (% L)
  counts: int  # numero di digit (n D)
  note: str = ""


SPECS: dict[Instrument, dict[Quantity, list[RangeSpec]]] = {
    # --------------------------------------------------------------------------
    # AGILENT U1232A (6000 counts)
    # --------------------------------------------------------------------------
    "U1232A": {
        "VDC": [
            RangeSpec(0.600, 0.0001, 0.5, 2, "Richiede Null per offset termico"),
            RangeSpec(6.0, 0.001, 0.5, 2),
            RangeSpec(60.0, 0.01, 0.5, 2),
            RangeSpec(600.0, 0.1, 0.5, 2),
        ],
        "IDC": [
            RangeSpec(60e-6, 0.01e-6, 1.0, 2),
            RangeSpec(600e-6, 0.1e-6, 1.0, 2),
            RangeSpec(6.0, 0.001, 1.0, 3),
            RangeSpec(10.0, 0.01, 1.0, 3, "Continuo fino a 10 A (>10 A: +0.3%)"),
        ],
        "R": [
            RangeSpec(600.0, 0.1, 0.9, 3, "Richiede Null puntali"),
            RangeSpec(6e3, 1.0, 0.9, 3, "Richiede Null puntali"),
            RangeSpec(60e3, 10.0, 0.9, 3),
            RangeSpec(600e3, 100.0, 0.9, 3),
            RangeSpec(6e6, 1e3, 0.9, 3, "RH < 60%"),
            RangeSpec(60e6, 10e3, 1.5, 3, "RH < 60%"),
        ],
        "C": [
            RangeSpec(1000e-9, 1e-9, 1.9, 2, "Richiede Null puntali"),
            RangeSpec(10e-6, 0.01e-6, 1.9, 2, "Richiede Null puntali"),
            RangeSpec(100e-6, 0.1e-6, 1.9, 2),
            RangeSpec(1000e-6, 1e-6, 1.9, 2),
            RangeSpec(10e-3, 0.01e-3, 1.9, 2),
        ],
    },
    # --------------------------------------------------------------------------
    # METRIX MTX 3292 (100000 punti)
    # --------------------------------------------------------------------------
    "MTX3292": {
        "VDC": [
            RangeSpec(0.100, 1e-6, 0.1, 30, "Solo portata manuale + REL"),
            RangeSpec(1.000, 10e-6, 0.05, 8),
            RangeSpec(10.0, 0.1e-3, 0.03, 8),
            RangeSpec(100.0, 1e-3, 0.03, 8),
            RangeSpec(1000.0, 10e-3, 0.035, 8),
        ],
        "IDC": [
            RangeSpec(1000e-6, 10e-9, 0.1, 15),
            RangeSpec(10e-3, 0.1e-6, 0.08, 8),
            RangeSpec(100e-3, 1e-6, 0.08, 8),
            RangeSpec(1000e-3, 10e-6, 0.15, 8),
            RangeSpec(10.0, 100e-6, 0.5, 15),
            RangeSpec(20.0, 1000e-6, 0.5, 15, "Portata 100 A limitata a 20 A (<30s)"),
        ],
        "R": [
            RangeSpec(100.0, 0.01, 0.2, 10, "Funzione 100 Ohm dedicata"),
            RangeSpec(1000.0, 0.01, 0.1, 8),
            RangeSpec(10e3, 0.1, 0.1, 8),
            RangeSpec(100e3, 1.0, 0.07, 8),
            RangeSpec(1000e3, 10.0, 0.07, 8),
            RangeSpec(10e6, 100.0, 1.0, 80),
            RangeSpec(50e6, 1e3, 3.0, 80, "Specificata fino a 50 MOhm su portata 100 MOhm"),
        ],
        "C": [
            RangeSpec(1e-9, 1e-12, 2.5, 15, "0.100 - 1.000 nF"),
            RangeSpec(10e-9, 10e-12, 1.0, 8, "0.1 - 10.00 nF"),
            RangeSpec(100e-9, 0.1e-9, 1.0, 8, "1 - 100.0 nF"),
            RangeSpec(1000e-9, 1e-9, 1.0, 10, "10 - 1000 nF"),
            RangeSpec(10e-6, 0.01e-6, 1.0, 10),
            RangeSpec(100e-6, 0.1e-6, 1.0, 10),
            RangeSpec(1e-3, 1e-6, 1.0, 15),
            RangeSpec(10e-3, 10e-6, 1.5, 15),
        ],
    },
    # --------------------------------------------------------------------------
    # METRIX MTX 3293 (100000 punti)
    # --------------------------------------------------------------------------
    "MTX3293": {
        "VDC": [
            RangeSpec(0.100, 1e-6, 0.1, 30, "Solo portata manuale + REL"),
            RangeSpec(1.000, 10e-6, 0.05, 8),
            RangeSpec(10.0, 0.1e-3, 0.02, 8),
            RangeSpec(100.0, 1e-3, 0.02, 8),
            RangeSpec(1000.0, 10e-3, 0.03, 8),
        ],
        "IDC": [
            RangeSpec(1000e-6, 10e-9, 0.1, 15),
            RangeSpec(10e-3, 0.1e-6, 0.08, 8),
            RangeSpec(100e-3, 1e-6, 0.08, 8),
            RangeSpec(1000e-3, 10e-6, 0.15, 8),
            RangeSpec(10.0, 100e-6, 0.5, 15),
            RangeSpec(20.0, 1000e-6, 0.5, 15, "Portata 100 A limitata a 20 A (<30s)"),
        ],
        "R": [
            RangeSpec(100.0, 0.01, 0.2, 10, "Funzione 100 Ohm dedicata"),
            RangeSpec(1000.0, 0.01, 0.1, 8),
            RangeSpec(10e3, 0.1, 0.1, 8),
            RangeSpec(100e3, 1.0, 0.07, 8),
            RangeSpec(1000e3, 10.0, 0.07, 8),
            RangeSpec(10e6, 100.0, 1.0, 80),
            RangeSpec(50e6, 1e3, 3.0, 80, "Specificata fino a 50 MOhm su portata 100 MOhm"),
        ],
        "C": [
            RangeSpec(1e-9, 1e-12, 2.5, 15, "0.100 - 1.000 nF"),
            RangeSpec(10e-9, 10e-12, 1.0, 8, "0.1 - 10.00 nF"),
            RangeSpec(100e-9, 0.1e-9, 1.0, 8, "1 - 100.0 nF"),
            RangeSpec(1000e-9, 1e-9, 1.0, 10, "10 - 1000 nF"),
            RangeSpec(10e-6, 0.01e-6, 1.0, 10),
            RangeSpec(100e-6, 0.1e-6, 1.0, 10),
            RangeSpec(1e-3, 1e-6, 1.0, 15),
            RangeSpec(10e-3, 10e-6, 1.5, 15),
        ],
    },
}


def calcola_incertezza_dmm(
    valore: float,
    grandezza: Quantity,
    strumento: Instrument = "MTX3292",
    includi_portate_manuali: bool = True,
) -> dict:
  """
    Seleziona il miglior fondoscala (minimo possibile >= |valore|) e calcola:
      - errore massimo e incertezza tipo di scala (distribuzione uniforme / sqrt(3))
      - errore massimo e incertezza tipo di digit (distribuzione uniforme / sqrt(3))
      - incertezza combinata in quadratura
    Tutti i valori in ingresso e in uscita sono espressi in unità SI (V, A, Ohm, F).
    """
  abs_val = abs(valore)
  if abs_val == 0:
    raise ValueError("Il valore della misura deve essere diverso da zero.")

  ranges = SPECS[strumento][grandezza]
  if not includi_portate_manuali:
    ranges = [
        r
        for r in ranges
        if "manuale" not in r.note.lower() and "100 Ohm" not in r.note
    ]

  valid_ranges = [r for r in ranges if abs_val <= r.full_scale]
  if not valid_ranges:
    max_fs = max(r.full_scale for r in ranges)
    raise ValueError(
        f"Fuori portata (O.L.): |{valore}| supera il fondoscala massimo ({max_fs}) "
        f"per {strumento} [{grandezza}]."
    )

  best = min(valid_ranges, key=lambda r: r.full_scale)

  delta_scala = (best.pct_reading / 100.0) * abs_val
  delta_digit = best.counts * best.resolution

  sigma_scala = delta_scala / math.sqrt(3.0)
  sigma_digit = delta_digit / math.sqrt(3.0)
  sigma_tot = math.hypot(sigma_scala, sigma_digit)

  return {
      "strumento": strumento,
      "grandezza": grandezza,
      "valore": valore,
      "fondoscala": best.full_scale,
      "risoluzione": best.resolution,
      "specifica": f"{best.pct_reading}% L + {best.counts} D",
      "nota": best.note,
      "delta_scala": delta_scala,
      "delta_digit": delta_digit,
      "sigma_scala": sigma_scala,
      "sigma_digit": sigma_digit,
      "sigma_tot": sigma_tot,
      "sigma_rel_pct": (sigma_tot / abs_val) * 100.0,
  }


if __name__ == "__main__":
    esempi = [
      (14.999, "VDC", "MTX3292"),       # V+ = 14.999 V (fondoscala 100 V)
      (15.005, "VDC", "MTX3292"),       # V- = 15.005 V (fondoscala 100 V)
      (67.243e3, "R", "MTX3292"),       # Rin = 67.243 kOhm (fondoscala 100 kOhm)
      (825.14e3, "R", "MTX3292"),       # Rf pre = 825.14 kOhm (fondoscala 1000 kOhm)
      (209e-12, "C", "MTX3292"),        # Cf pre = 209 pF (fondoscala 1000 pF)
      (29e-12, "C", "MTX3292"),         # C cavetti (fondo) = 29 pF (fondoscala 1000 pF)
      (1.02, "VDC", "MTX3292")        # Vin = -1.02 V (fondoscala 0.2 V)
    ]

    for val, grand, strum in esempi:
        res = calcola_incertezza_dmm(val, grand, strum)
        print(f"=== {res['strumento']} | {res['grandezza']} = {res['valore']:.6g} ===")
        print(
            f"  Miglior fondoscala : {res['fondoscala']:.6g} (risoluzione:"
            f" {res['risoluzione']:.6g})"
        )
        print(
            f"  Specifica          : {res['specifica']}"
            + (f" [{res['nota']}]" if res["nota"] else "")
        )
        print(
            f"  sigma_scala (unif.): {res['sigma_scala']:.6g}  (Delta_max ="
            f" {res['delta_scala']:.6g})"
        )
        print(
            f"  sigma_digit (unif.): {res['sigma_digit']:.6g}  (Delta_max ="
            f" {res['delta_digit']:.6g})"
        )
        print(
            f"  sigma_tot (quad.)  : {res['sigma_tot']:.6g} "
            f" ({res['sigma_rel_pct']:.4f}%)\n"
        )