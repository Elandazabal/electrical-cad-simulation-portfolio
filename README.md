# Electrical CAD, Circuit Simulation & Automated Verification Portfolio
**Edinsson Javier Landazábal Hernández** | M.Sc. in Telematics | Ph.D. Candidate in Engineering (UNAB)  
[Google Scholar](https://scholar.google.com/citations?user=0F8bsZsAAAAJ)

## Overview
Senior Electrical & Control Systems Engineer with **16+ years of experience** in power electronics, analog/mixed-signal hardware design, embedded cyber-physical systems, and automated formal/simulation verification. Proficient in Linux CLI workflows (Debian/WSL2), **KiCad, ngspice, LTspice, MATLAB/Simulink, Maude, and Python (NumPy/SciPy)**.

---

## 1. Automated SPICE Simulation & Python Verification (`KiCad` + `ngspice` + `Python`)
Headless assertion-based verification workflow (`examples/spice-verification/`) that drives `ngspice` in batch mode from circuit netlists (`filter.cir`, `tb_run.cir`), performs AC frequency response and integrated thermal noise analysis (`np.trapezoid`), and validates engineering specifications programmatically (`checker.py`).

* **Tools:** `KiCad`, `ngspice` (batch CLI), `Python`, `NumPy`, `SciPy`
* **Working Files:**
  * [`filter.cir`](./examples/spice-verification/filter.cir) & [`tb_run.cir`](./examples/spice-verification/tb_run.cir) — Circuit netlist and simulation testbench
  * [`checker.py`](./examples/spice-verification/checker.py) — Automated pass/fail specification verifier

---

## 2. Embedded Hardware & PCB CAD Design (`KiCad` + `LTspice` + `3D CAD`)
Full-cycle hardware development from schematic capture and SPICE validation to PCB layout, galvanic isolation stages, and custom mechanical enclosures.

* **Working Project (`REACTIVATE_casa_malla`):** [`examples/kicad-hardware-design/`](./examples/kicad-hardware-design/) — Complete KiCad project (`REACTIVATE_casa_malla.kicad_pro`, `.kicad_sch`, `.kicad_pcb`)
* **Applied Industrial & Embedded Systems:**
  * Cleanroom pass-through motor timing and control modules (Clínica FOSCAL Internacional).
  * ESP32-based smart ozone disinfection and wearable ergometry hardware (sensor signal conditioning, isolated power switching, custom PETG/ASA enclosures in Siemens NX / Autodesk Fusion).
* **Tools:** `KiCad`, `LTspice`, `Proteus`, `Siemens NX`, `Autodesk Fusion`, `C++ (ESP32)`

---

## 3. Scientific Computing, Hybrid Automata & Formal Verification (`Python` + `SciPy` + `Maude`)
* **High-Throughput Evolutionary Optimization:** Vectorized `SciPy` implementation achieving an **18x speedup** across 55 reproducible experimental runs, evaluating structural emergence (SSIM) under strict Shannon entropy conservation constraints ([`examples/evolutionary-optimization/`](./examples/evolutionary-optimization/)).
* **Cyber-Physical Systems & Formal Verification:** State-space reachability and timing invariant verification using Rewriting Logic (`Maude 3.4`) and dynamical hybrid models ([`01_plant_ergo.maude`](./examples/cps-formal-verification/01_plant_ergo.maude), [`02_human_submodels.maude`](./examples/cps-formal-verification/02_human_submodels.maude), [`03_wearable_wcps.maude`](./examples/cps-formal-verification/03_wearable_wcps.maude)).
