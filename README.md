# Perfect Reaction Project

Webcam demo with:
- MediaPipe hand gesture detection
- reaction cards with multiple images per state
- custom asset cycling
- particle / HUD effects
- contour-based egg detection with labels
- face + basic emotion labels using OpenCV cascades

## Requirements

- Python 3.10+
- A webcam

## Run

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
python main.py
```

## Hotkeys

- `0` = return to live hand detection
- `1` = open palm card
- `2` = peace card
- `3` = point card
- `4` = rock card
- `5` = power card
- `n` = next picture for the current state
- `b` = previous picture for the current state
- `e` = toggle egg detection
- `f` = toggle face emotion labels
- `r` = clear particles
- `q` or `Esc` = quit

## Notes

- Egg detection is a first-pass prototype based on color + ellipse shape, so it works best with a real egg against a simple background.
- Face emotion is heuristic, not a deep-learning emotion model. It is mainly tuned to show labels like `happy`, `surprised`, `neutral`, and `sleepy`.
- If the hand model is missing, the script downloads `hand_landmarker.task` on first run.
- Webcam frames stay on the local machine; the app does not upload camera data.

## Tests

```bash
pip install pytest
python -m pytest -q
```
