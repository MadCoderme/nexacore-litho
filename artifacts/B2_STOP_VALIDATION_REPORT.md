# Architecture B2-Catadioptric — End-to-End Validation Report (Experiments 1–12)

**Generated:** `2026-11-30 15:07:49 UTC` | **Runtime:** `35.5 s` | **Overall System Status:** **ALL 12 EXPERIMENTS PASS**

---

## 1. Executive KPI Scorecard (Phase 1: Experiments 1–8)

| Exp | Subsystem | Key Simulated Metrics | Pass Gate | Status |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Catadioptric Optics (`L1–L4 + M1–M2`)** | Max WFE `13.01 nm` (`Mean 10.33 nm`), Strehl `0.9099`, NA `0.6500`, M `50.00×`, Tel `0.0028°`, Dist `7.48 nm`, Clr `+10.77 mm`, WD `12.46 mm`, BBox `540.8 mm` | `<13.3 nm`, `>0.90`, `<0.30°`, `<15 nm`, `>5 mm`, `>=10 mm`, `<600 mm` | **PASS** |
| **1-Audit** | **Corning 7980 & Option-C Metrology** | `D_max = 40.32 mm`, `t_edge = 2.63 mm`, Thru `75.9%`, Ghost `0.0175%`, DPSS dZ `1.70 nm`, Invar-36 Drift `4.20 nm` | `<=65 mm`, `>=2.5 mm`, `<0.5%`, `<5 nm`, `<10 nm` | **PASS** |
| **2** | **DMD Blazed Grating & Speckle** | DPSS Blaze `75.0%`, Centroid `0.005°`, Speckle `C = 1.39%`, DMD `1.33 mW/cm²`, Wafer `1898.0 mW/cm²` | `>60%`, `<0.05°`, `<1.5%`, `<2.0`, `>=50 mW/cm²` | **PASS** |
| **3** | **Vector Abbe & Bossung (Exp 1 Pupil)** | Pupil RMS `10.81 nm` (0.00% mismatch), NILS `2.70`, Contrast `0.864`, Overlap DoF `450 nm`, EL `9.4%` | `>2.0`, `>0.45`, `>=250 nm`, `>=8.0%` | **PASS** |
| **4** | **OS³L Scanner, Topology & DMD Timing** | Grid `27.0 nm`, Write `2.02 min` (`4.5 mm/s`), DMD `20.8/23.1 kHz`, FPGA `2.25 nm`, EPE `9.6 nm`, Topo `1/1 fg, 4/4 h` | `<54 nm`, `<5 min`, `<=23.1 kHz`, `<5 nm`, Intact | **PASS** |
| **5** | **MRF Surface Roughness & Kirk Flare** | Kirk Flare `0.14%` (System TIS `0.12%`), Flare-Degraded NILS `2.28` (at `0.25 nm` HSF / `0.45 nm` MSF) | `<2.5%` Flare, `>2.0` NILS | **PASS** |
| **6** | **Monte Carlo & Real Optiland 60×6 SVD** | `κ(J) = 58.20` (`60×6`, `M2 + Barrel_Z`), Yield `10.0% → 100.0%` (`<14.8 nm`), P95 Stroke `83.7 µm` / `0.0247°` | `κ < 100`, `>90%`, `<200 µm`, `<0.10°` | **PASS** |
| **7A** | **3-Axis Piezo Leveling (`Z, Rx, Ry`)** | Dynamic Focus+Tilt Error `1.0 nm` RMS (vs 1-Axis Z-Only `48.8 nm`), Peak `2.0 nm` | `<40 nm` RMS, `<120 nm` Peak | **PASS** |
| **7B** | **KrF CAR Resist & Quasar DILT** | Raw EPE `8.95 nm →` Post-DILT EPE `8.07 nm`, Topo `INTACT` (`1/1 fg, 4/4 h`), PVB `1.23 nm`, AMC Drift `2.40 nm` | `<10.0 nm` EPE, Intact, `<20 nm` PVB, `<5 nm` AMC | **PASS** |
| **8A** | **266 nm BARC Standing-Wave TMM** | `R_sub = 0.31%` (No BARC `57.5%`), Swing `4.76%` (No BARC `84%`), `±3 nm` tol `0.34%` (`d_BARC = 133 nm`) | `<1.0%` R_sub, `<5.0%` Swing, `<1.5%` tol | **PASS** |
| **8B** | **Multi-Layer Overlay Budget (10k MC)** | Total `3σ` Overlay `26.47 nm` (RSS `26.28 nm`), P99.7 Radial `29.5 nm`, `130 nm CMOS Ready (<30 nm 3σ)` | `<30.0 nm` (130 nm) / `<45.0 nm` (180 nm) | **PASS** |

---

## 2. Phase 2: 3D Mechanical-Thermal-Optical STOP Scorecard (Experiments 9–12)

| Exp | Subsystem | Key Simulated Metrics | Pass Gate | Status |
| :--- | :--- | :--- | :--- | :--- |
| **9** | **3D Machine CAD & Ray-Clash (`build123d`)** | Clashes `0`, Min Ray Margin `2.60 mm`, Abbe `h=6.5 mm`, Option-C Clr `5.70 mm`, Mass `423.9 kg` (`.step` + `.stl` exported) | `0 clashes`, `>=2.0 mm`, `<=10.0 mm`, `>=5.0 mm` | **PASS** |
| **10** | **3D Structural Gravity, Modal & Vibration FEA** | `f1_elastic = 323.15 Hz`, RMS Vib `0.070 nm`, 1g Tilt `0.85 µrad`, Cantilever Bench err `δ=0.93% / f1=0.44%` | `>120 Hz`, `<10.0 nm`, `<200 µrad`, Bench `<5%` | **PASS** |
| **11** | **3D 4-Hour Thermal Soak & `dn/dT` FEA** | Lens `ΔT = 0.146 K` (`Δn = +1.45e-06`), Option-C Drift `5.38 nm`, Focus Drift `-65.5 nm`, Bar Bench err `2.47e-13%` | `<0.30 K`, `<10.0 nm`, `|ΔZ|<200 nm`, Bench `<1%` | **PASS** |
| **12** | **Closed-Loop STOP (`B2 Recommended`)** | Post-STOP WFE `13.32 nm` (Nom `13.01`), Strehl `0.9058`, `3σ` Overlay `23.01 nm`, 130 nm SRAM EPE `9.14 nm` & `INTACT (1/4)` | `<14.8 nm`, `>0.88`, `<30.0 nm`, `<10.0 nm & INTACT` | **PASS** |

---

## 3. Closed-Loop STOP Hardware Stress-Test Comparison (Experiment 12)

| Configuration | Post-STOP WFE (nm) | Min Strehl | 3σ Overlay (nm) | 130 nm SRAM EPE (nm) | SRAM Topology | Overall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Perturbation Identity** | `13.0080` (`Δ=0.000000`) | `0.9099` | `26.47` | `9.13` | `INTACT (1/4)` | **PASS** |
| **B2 Recommended (Invar-36 + Coldplates + Isolators + 3-Axis AF)** | `13.32` | `0.9058` | `23.01` | `9.14` | `INTACT (1/4)` | **PASS** |
| **Budget Aluminum + No Coldplates** | `49.03` | `0.2615` | `158.19` | `12.26` | `OPEN CIRCUIT (2/1)` | **FAIL** |
| **Isolators Disabled (Noisy Floor)** | `13.32` | `0.9058` | `190.36` | `10.58` | `BRIDGED HOLES (1/3)` | **FAIL** |
| **1-Axis Z Autofocus Only** | `23.56` | `0.7338` | `23.01` | `9.25` | `BRIDGED HOLES (1/3)` | **FAIL** |

---

## 4. Derived Hardware & Procurement RFQ Specifications

1. **Projection Optics Barrel (Catadioptric `L1–L4` + `M1–M2`, `NA = 0.65`, `M = 50.0×`):**
   - **Front Refractive Group (`L1–L4`):** Coaxial Corning 7980 UV-grade fused silica (`n = 1.49968 @ 266.0 nm`, `dn/dT = +9.9e-6 K^-1`), `D_max = 40.3 mm`, `t_edge >= 2.63 mm`, V-coat AR `R <= 0.25%/surface @ 266 nm`. `L1–L3` pure spheres; `L4` rear surface mild rotationally symmetric even-asphere (`r2 = -76.434 mm`, `k = +0.00537`, `A4 = -3.869e-08`, `A6 = -1.480e-10`, `A8 = -8.977e-13`).
   - **Off-Axis Mirror Relay (`M1–M2`):** Zerodur substrates, `±9.5°` gentle fold, `210 mm` `M1→M2` spacing, `Al + MgF2` (`R >= 88% @ 266 nm`), MRF superpolishing **`HSF <= 0.25 nm` RMS** and **`MSF <= 0.45 nm` RMS** (limiting Kirk flare to `0.14%`).
2. **3D Mechanical Frame, Isolation & Thermal Management (Phase 2 STOP Verified):**
   - **CAD Assembly (`artifacts/cad/b2_full_machine.step` / `.stl`):** `800×650×120 mm` granite metrology base on 4× `2.0 Hz` pneumatic isolators, dual-column Steel-304 gantry + **Invar-36 metrology bridge** (`f1_elastic = 323.2 Hz > 120 Hz`, `0` UV ray clashes, `2.60 mm` min ray margin).
   - **Thermal Control:** Active water-cooled coldplates on XY linear motors + remote-chilled 266 nm DPSS laser head + ULPA laminar airflow (`h = 15 W/m²K`) maintaining 4-hour soak lens barrel `ΔT = 0.146 K < 0.30 K` and Option-C drift `5.38 nm < 10.0 nm`.
   - **Active Compensation:** 3-axis piezo leveling (`Z, Rx, Ry`, `1.0 nm` RMS) + periodic Option-C fiducial recalibration (`30 min`), sustaining Post-STOP **`13.32 nm` WFE**, **`0.9058` Strehl**, **`23.01 nm` 3σ Overlay**, and **`9.14 nm` 130 nm 6T SRAM EPE (`INTACT 1/4`)**.
