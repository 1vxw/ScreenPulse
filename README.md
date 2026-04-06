# Overlays

A lightweight OCR overlay app for grabbing on-screen regions and logging sepecific values.

## Quick start

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -e .[dev]
```

2. Run the overlay app:

```bash
overlays
```

3. Run tests:

```bash
pytest
```

## How to use

1. Drag to draw a green selection box around the value you want.
2. Press `R` to start live OCR.
3. Press `R` again to stop.

### Useful shortcuts

- `R` Toggle live OCR
- `M` Toggle realtime/stable mode
- `N` Toggle numeric mode
- `L` Toggle compact log (overwrite vs append)
- `C` Clear all regions
- `Backspace` Remove last region
- `T` Toggle click-through
- `Enter` Capture once
- `Esc` Quit

## Project layout

- `src/overlays/` - Python package
- `src/overlays/apps/overlay/` - UI app entrypoint
- `src/overlays/ocr/` - OCR components
- `src/overlays/core/` - Core datatypes
- `src/overlays/utils/` - Utilities
- `scripts/` - Helper scripts

## Notes

- The app uses RapidOCR with ONNXRuntime; the first run will download models automatically.
- Logs are written to `overlay.log` in the `v2` folder.
