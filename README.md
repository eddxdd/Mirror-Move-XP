# Mirror Move XP

*Author note: this is still rough—expect gaps, bugs, and missing polish before it works smoothly end-to-end.*

Desktop helper for **RPG Maker XP** (and workflows like **Pokémon Essentials**): turn a **screenshot** of a map plus your **tileset** (and optional autotiles) into **three tile layers** you can export and open in the editor.

## Why it exists

Rebuilding or studying maps from a reference image is tedious if you place every tile by hand. This project **matches each grid cell** of the screenshot to tiles from your tileset using color, structure, and optional extras (CLIP text categories, learned map priors, metadata). It is **not** pixel-perfect magic: screenshots are composited, tilesets are huge, and similar-looking tiles get confused—especially buildings. The goal is a **strong draft** you refine in RPG Maker XP.

## Stack

| Layer | Tech |
|--------|------|
| **Desktop UI** | [Tauri 2](https://tauri.app/) + [React 19](https://react.dev/) + TypeScript + Vite |
| **Analysis engine** | Python 3, [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/) |
| **Vision / math** | [OpenCV](https://opencv.org/), NumPy, [Numba](https://numba.pydata.org/) (fast per-cell scoring) |
| **Ruby data** | [rubymarshal](https://pypi.org/project/rubymarshal/) to read `Tilesets.rxdata` / `Map*.rxdata` for autotile order and **terrain priors** |
| **Optional ML** | [PyTorch](https://pytorch.org/) + [Transformers](https://huggingface.co/docs/transformers) (CLIP, optional in the UI) |

The UI talks to the engine over **`http://127.0.0.1:8765`**. Shared API shapes live in **`Shared/`**.

## Repository layout

```
App/           # Tauri + React frontend
Engine/        # Python package mirror_move_xp_engine + run_engine.py
Shared/        # api-contract.ts / .json
```

## Development

1. **Python engine**
   ```bash
   cd Engine
   pip install -r requirements.txt
   python run_engine.py
   ```
2. **Desktop app** (another terminal)
   ```bash
   cd App
   npm install
   npm run tauri dev
   ```

Production build: from `App/`, run `npm run tauri build` (Rust toolchain required).

## Notable engine features

- **Manual grid** on the screenshot (tile size + offset).
- **Terrain priors** — optional JSON from your **`Map*.rxdata`** maps using the same tileset; biases tile transitions; optional cross-map edge JSON. Build with:
  ```bash
  cd Engine
  python -m mirror_move_xp_engine.build_terrain_priors --help
  ```
- **Optional CLIP** — text-guided categories (optional).
- **Optional tile tags** — `*.tags.json` beside the tileset for semantic hints.
- **Export** — preview PNG and map data for XP / Essentials workflows.

## Monorepo note

If this project lives inside a parent folder (e.g. `PokeROM/Mirror Move XP/`), the parent may have a README that uses the `Mirror Move XP/` path prefix for the same instructions.

## Your game data

The app expects paths like `Graphics/`, `Exports/`, and `Data/` next to the tool when you run it locally. Those folders are **gitignored** so tilesets, screenshots, and builds are not committed (copyright and repo size). Clone the repo, then point the UI at your own Pokémon Essentials / RPG Maker XP project folders.

## License

Add a `LICENSE` file when you publish; this README does not specify one.
