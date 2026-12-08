# Scaletta Cronometrata — Amplificatore Invertente (Durata: ~5 min 45 s)

> **Obiettivo di ritmo:** Arrivare alla **Slide 13** intorno al minuto **4:00**, così da avere circa **1 minuto e 45 secondi** per chiudere con calma l'analisi ad alta frequenza (fase, modello a 2 poli, sweep di $C_p$) e le conclusioni.  
> **Nota:** Le tabelle complete (VTC e Bode) vanno solo citate come supporto visivo, mentre gli zoom (`\only<2>`) accompagnano lo stesso discorso senza aprire nuovi argomenti.

---

## 1. Introduzione e Parametri Circuitali (`0:00 – 0:35` | 35 s)
* **Frontespizio + Slide 1 (Parametri circuitali)**
  * Presentazione rapida della configurazione invertente, dei componenti misurati ($R_1 = 14.997\,\mathrm{k}\Omega$, $R_F = 67.19\,\mathrm{k}\Omega$) e dei parametri parassiti inclusi nella simulazione LTspice (cavi e sonde $10\times$).
  * Richiamo del guadagno teorico nominale a centro banda:
    $$A_{\mathrm{teo}} = -\frac{R_F}{R_1} = -4.480 \pm 0.001$$

---

## 2. Regime Lineare e di Saturazione (`0:35 – 1:45` | 1 min 10 s)
* **Slide 2–3 (Regime di linearità e residui — 40 s)**
  * Verifica puntuale a $1\,\mathrm{kHz}$: $A_{\mathrm{exp}} = -4.50 \pm 0.05_{\mathrm{cas}} \pm 0.12_{\mathrm{sis}}$, pienamente compatibile con la teoria ($t_{\mathrm{exp}} = 0.12$).
  * Passaggio agli zoom e ai residui per mostrare l'ottimo accordo con la simulazione e il lieve offset residuo ($\sim 30\,\mathrm{mV}$ in uscita), legato a off-set DC e quantizzazione.
* **Slide 4 (Regime di saturazione + zoom — 30 s)**
  * Clipping simmetrico intorno a $\pm 14.5\,\mathrm{V}$ ($V_{\mathrm{pp}} \approx 28.7\text{--}29.2\,\mathrm{V}$).
  * Lo zoom evidenzia il piccolo scarto ($\sim 0.2\,\mathrm{V}$) sui plateau di saturazione tra misure reali e modello LTspice.

---

## 3. Curva Caratteristica VTC (`1:45 – 3:05` | 1 min 20 s)
* **Slide 5–6 (Curva VTC: punti, fit ODR e compatibilità — 55 s)**
  * Citare i $14$ punti acquisiti ($11$ nella zona lineare e $4$ in saturazione, evidenziati dallo zoom).
  * Risultati del fit lineare ODR sulla regione lineare: pendenza $m = 4.47 \pm 0.03_{\mathrm{cas}} \pm 0.08_{\mathrm{sis}}$ ($\chi^2/\mathrm{ndf} = 3.79/8 = 0.47$, $p = 87.6\%$) e tensione di saturazione $V_{\mathrm{sat}} = (29.2 \pm 0.3_{\mathrm{cas}} \pm 0.5_{\mathrm{sis}})\,\mathrm{V}$.
  * Sottolineare la piena compatibilità statistica con la teoria ($t = 0.07$), la misura puntuale ($t' = 0.14$) e l'intercetta nulla ($t_q = 0.61$).
* **Slide 7 (Confronto VTC con simulazione LTspice — 25 s)**
  * Ottimo accordo globale tra dati sperimentali e simulazione su entrambi i regimi ($\chi^2/\mathrm{ndf} = 0.67$, $\mathrm{ndf} = 14$, $p = 80.5\%$).

---

## 4. Risposta in Frequenza: Modello a 1 Polo (`3:05 – 5:00` | 1 min 55 s)
* **Slide 8–9 (Misura puntuale e diagramma di Bode — 40 s)**
  * Citare la scansione su $16$ frequenze fino a $1\,\mathrm{MHz}$ e la stima diretta alla soglia $-3\,\mathrm{dB}$ ($f_{H,\mathrm{p}} = 480 \pm 10_{\mathrm{cas}} \pm 30_{\mathrm{sis}}\,\mathrm{kHz}$).
  * Introduzione del fit non lineare con il modello a singolo polo dominante.
* **Slide 10–11 (Confronto fit libero vs vincolato + zoom — 45 s)**
  * Confronto tra fit a $2$ parametri liberi ($f_H = 460\,\mathrm{kHz}$) e fit vincolato ad $A_0 = 4.47$ dalla VTC ($f_H = 472 \pm 9_{\mathrm{cas}} \pm 29_{\mathrm{sis}}\,\mathrm{kHz}$, $t = 0.13$ rispetto alla stima diretta).
  * Lo zoom intorno al ginocchio mostra la lieve sottostima del modello a $1$ polo ad alta frequenza.
* **Slide 12 (Confronto Bode con LTspice + zoom — 30 s)**
  * La simulazione nominale ($f_{H,\mathrm{sim}} = 452.3\,\mathrm{kHz}$) è statisticamente compatibile con i dati ($\chi^2/\mathrm{ndf} = 24.97/16 = 1.56$, $p = 7.04\%$), ma lo zoom sui residui evidenzia una deviazione sistematica verso $1\,\mathrm{MHz}$.

---

## 5. Analisi ad Alta Frequenza e Conclusioni (`5:00 – 6:00` | 1 min 00 s)
* **Slide 13–15 (Fase a $478\,\mathrm{kHz}$, fit a 2 poli e sweep $C_p$ — 35 s)**
  * **Slide 13:** A $478\,\mathrm{kHz}$ lo sfasamento misurato è $\Delta\phi_{\mathrm{exp}} \approx 110.1^\circ$ contro $\sim 134^\circ$ del modello a $1$ polo ($\Delta\phi_{\mathrm{extra}} \approx -23.9^\circ$, corrispondente a un ipotetico polo a $f_{p2} \approx 1.08\,\mathrm{MHz}$, ad esempio con $C_p \approx 12\,\mathrm{pF}$).
  * **Slide 14:** Il fit in modulo a $2$ poli collassa su poli coincidenti ($f_{p1} = f_{p2} \approx 763\,\mathrm{kHz}$, $\chi^2/\mathrm{dof} = 0.33$, tipico overfitting) e prevede comunque $115.8^\circ$ a $478\,\mathrm{kHz}$.
  * **Slide 15:** Lo sweep in LTspice di $C_p$ ($0\text{--}30\,\mathrm{pF}$) mostra che una capacità parassita altera anche il modulo al taglio, escludendola come unica spiegazione.
* **Slide 16 (Conclusioni — 25 s)**
  * Riepilogo delle tre stime di riferimento adottate:
    * $A_0 = -4.47 \pm 0.03_{\mathrm{cas}} \pm 0.08_{\mathrm{sis}}$ (fit lineare VTC)
    * $V_{\mathrm{sat}} = (29.2 \pm 0.3_{\mathrm{cas}} \pm 0.5_{\mathrm{sis}})\,\mathrm{V}$ (curva VTC)
    * $f_H = (472 \pm 9_{\mathrm{cas}} \pm 29_{\mathrm{sis}})\,\mathrm{kHz}$ (fit Bode vincolato ad $A_0$ da VTC)
  * Chiusura fisica: il modello a singolo polo descrive bene linearità e modulo, mentre lo sfasamento extra ad alta frequenza indica la presenza di poli interni dell'operazionale e/o parassiti distribuiti.