# NexaCore Litho Studio

Interactive **3D Maskless Photolithography & Computational Lithography Studio** powered by the Architecture B2 digital twin (`Optiland`, `PyTorch`, `gdstk`, `build123d`, `trimesh`, `scikit-fem`, `Three.js`, and `FastAPI`).

Explore real industrial 3D lithography hardware on a live optical bench, load or upload IC layouts (`GDSII` / `OASIS` / `SVG` / `PNG`), run real-time **Vector Abbe + PyTorch DILT** printability audits, watch a full 5-stage wafer-load → exposure → unload animation, and export the simulation as an `.mp4` video.

---

## Supported Machine Tiers

| Machine Preset | Tier | Est. BOM | Wavelength & NA | Min Dense CD | Highlights |
| :--- | :--- | ---: | :--- | ---: | :--- |
| **Edu-405 Desktop** | Educational / Maker | **~$2,390** | 405 nm · NA 0.25 (10×) | ~713 nm | 2020/4040 Al-6061 extrusions, DLP4500, ESD workbench |
| **Pro-365 i-Line** | University / Lab | **~$62,200** | 365 nm · NA 0.45 (20×) | ~357 nm | Granite benchtop, Steel-304 gantry, DLP7000UV, M6 optical table |
| **Flagship B2-266** | Accessible Sub-150 nm | **~$121,300** | 266 nm · NA 0.65 (50×) | **~139 nm** | Corning 7980 + MRF Zerodur Catadioptric, Dual-DMD SMO, OS³L, Invar-36 |
| **Industrial KrF-248** | Fab Production Reference | **~$5.5M** | 248 nm · NA 0.85 (4×) | ~99 nm | 6-inch quartz reticle 4× scanner, Zerodur frame, 300 mm dual stage |

Users can also customize optics, NA, wavelength, and structural materials in the **Custom Machine Builder**.

---

## Key Features

### 1. Public 3D Web Studio (`web/` + `src/b2_sim/web_api/`)
- **Light & Dark Studio Themes:** Clean, minimal startup-grade interface with a live theme switcher and decluttered machine selector modal featuring static light/dark CAD previews.
- **Physical PBR 3D CAD & Optical Bench:** Solid industrial materials (gabbro granite, brushed 304 steel, Invar-36, black-anodized lens barrels, Corning 7980 fused silica, Zerodur mirrors, cleanroom ULPA hood) mounted on tier-appropriate benches (ESD workbench, M6 honeycomb optical table, or fab plinth).
- **5-Stage Live Printing Animation & Movie Cam:**
  1. **Wafer Load & Showcase Tour** — Silicon wafer slides onto the vacuum chuck during a 135° exterior orbit.
  2. **DMD Pattern Load** — Auto-switches housing to close-up translucent view as the chip pattern loads onto the DMD.
  3. **Oblique Laser Exposure** — Downward UV photon stream & synchronized serpentine die-by-die exposure.
  4. **PEB & Wafer Unload** — Resist development and smooth wafer ejection toward the camera.
  5. **Printed Wafer Showcase** — Camera inspection of the patterned dies & EPE/topology verdict.
- **MP4 Video Export:** One-click **Export MP4** in the playback bar (browser-native `MediaRecorder` or server-side `ffmpeg` H.264 transcoding via `POST /api/export/mp4`).
- **Built-in IC & Microfab Library + Custom Uploads:**
  - `SKY130 / 130 nm 6T SRAM Bitcell`
  - `NE555 Timer IC (Comparator + Flip-Flop M1)` *(140–150 nm mixed-signal transistor network)*
  - `74LS08 Quad 2-Input AND Gate IC` *(2×2 quad AND transistor array)*
  - `IHP SG13G2 Metal-1 Inverter`, `45° Routed Bus (DRC-Clean / DRC-Violation)`, `5G SAW IDT`, `SOI Photonics Directional Coupler`, `2.0 µm Microfluidic T-Junction`, `1.5 µm Biosensor IDT`
  - Upload `.gds` / `.oas` (with cell & layer ROI selector), `.svg`, or `.png`/`.jpg`.

### 2. Engineering Lab (`app/Home.py` & `app/pages/1..12_*.py`)
Full 12-experiment Architecture B2 verification suite covering Catadioptric optics (`Optiland`), DMD blazed-grating & speckle, Vector Abbe Bossung/SMO, OS³L oblique scanning, MRF polish flare, Monte Carlo + SVD alignment, 3-axis piezo dynamics + DILT, BARC TMM + 10k-trial overlay, 3D CAD, `scikit-fem` structural modal FEA, thermal soak FEA, and coupled STOP simulation.

---

## Quickstart

### 1. Run the 3D Web Studio (React + Three.js + FastAPI)
```bash
# Build frontend
cd web && npm install && npm run build && cd ..

# Start FastAPI + SPA server (requires Python >= 3.11 and ffmpeg for MP4 transcoding)
PYTHONPATH=src MPLCONFIGDIR=/tmp/matplotlib uvicorn b2_sim.web_api.server:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000`.

For frontend hot-reload development, run the backend on port `8000` and Vite in `web/`:
```bash
cd web && npm run dev
```

### 2. Run the Streamlit Engineering Lab
```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/matplotlib python scripts/precompute_public_presets.py
PYTHONPATH=src MPLCONFIGDIR=/tmp/matplotlib streamlit run app/app.py
```

### 3. Docker Compose
```bash
docker compose up --build
```
Open `http://localhost:8000`.

### 4. Deployment on Vercel (Split Architecture)
Because the Python backend uses `torch`, `build123d` (OpenCASCADE), `optiland`, and `ffmpeg` (exceeding Vercel's 250 MB serverless Python limit), deploy the **backend** on a Docker/container host (Railway, Fly.io, Render, or a VPS) and deploy `web/` on **Vercel** with `/api/*` and `/static/*` rewrites in `web/vercel.json` pointing to your backend URL.

---

## Running Tests
```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/matplotlib pytest -v tests/test_web_platform.py
```

---

## Repository Structure
```text
├── web/                  # React + TypeScript + Vite + Three.js 3D Litho Studio
├── src/b2_sim/           # Physics, optics, DILT, CAD, FEA, STOP, and FastAPI backend
├── app/                  # Streamlit multi-page Engineering Lab & Public Studio
├── configs/              # YAML configurations for machines & experiments 1–12
├── scripts/              # Preview renderers, preset precomputation, validation runner
├── artifacts/            # Precomputed JSON/NPZ/PNG caches & validation reports
├── tests/                # Pytest physics & web platform regression suite
├── Dockerfile
└── docker-compose.yml
```
