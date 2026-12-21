<p align="center">
  <img src="app/icon.png" width="128" alt="Kandinsky SR icon: a disc, half pixelated and half smooth">
</p>

<h1 align="center">Kandinsky SR</h1>

<p align="center">
  <b>Upscale any image ×4. Offline, on your Mac.</b><br>
  A free, open-source Mac app for the Kandinsky ImageSR 2.0 super-resolution model.
</p>

<p align="center">
  <a href="https://atlaska.github.io/kandinsky-sr-mac/"><b>Project page</b></a> ·
  <a href="#install"><b>Install</b></a> ·
  <a href="#credits"><b>Credits</b></a>
</p>

<p align="center">
  <img src="docs/img/app.jpg" alt="Kandinsky SR window: before/after split view on the left, queue and settings on the right">
</p>

## What it does

Kandinsky SR makes small images larger and sharper. Drop a photo, a render or a whole folder of frames onto the app, pick ×2 or ×4, and compare the result side by side with the original before saving it.

Everything runs on your Mac's GPU. No account, no upload, no internet connection needed after installation.

## Before / after

<p align="center">
  <img src="docs/img/detail_pair.jpg" alt="Detail at 100%: bicubic ×4 on the left, Kandinsky SR ×4 on the right">
  <br><sub>A 480 × 270 image enlarged ×4, shown at 100%. Left: standard bicubic resize. Right: Kandinsky SR, 1 min 16 s on an M2 Max.</sub>
</p>

At its default setting the model adds plausible detail that was not in the source, such as the lit windows above. For text and logos, move the **Creativity** slider toward *Faithful*.

## Features

- **Side-by-side comparison.** The before/after view fills the window. Drag the divider, press **B**, **S** or **A** to switch views, pinch to zoom, double-click for 100%.
- **Creativity in plain words.** One slider, from *Faithful* (text, logos) to *Invents detail* (textures, landscapes).
- **×1 clean-up.** Improve an image without resizing it.
- **Stable sequences.** Folders of frames run in order with a fixed seed, so animated sequences don't flicker.
- **Fully offline.** Network access and telemetry are switched off before the model loads. Suitable for confidential images.
- **Non-destructive.** Results are saved next to the original, in a `Kandinsky SR/` folder, as `name_x2.png`. Batches can be stopped at any time.
- **Any size.** Large images are processed in overlapping 1024 px tiles, so memory is never the limit.

## Requirements

| | |
|---|---|
| Mac | Apple Silicon (M1 or later) |
| System | macOS 14 or later |
| Disk | about 9 GB (8 GB of model weights) |
| Tools | [uv](https://docs.astral.sh/uv/) (`brew install uv`) |
| Speed | about 15 s per 1024 px output tile on an M2 Max |

## Install

```bash
git clone https://github.com/atlaska/kandinsky-sr-mac.git
cd kandinsky-sr-mac
./install.sh
```

The script sets up Python 3.12, downloads the BF16 model weights from Hugging Face (pinned to a tested release) and installs **Kandinsky SR.app** in `~/Applications`. Drop images on its icon, or use *Open With* in the Finder.

Logs are written to `~/Library/Logs/KandinskySR.log`.

## How it works

1. **Drop** images or folders on the window, the Dock icon, or via *Open With*.
2. **Tile**: each image is split into 1024 px tiles that overlap by 25%.
3. **Upscale**: one diffusion step per tile, BF16 on Metal (MPS), in a background thread so the interface stays responsive.
4. **Stitch**: tiles are blended back into one image and shown in the comparison view.
5. **Save** as PNG, TIFF, JPEG or WebP next to the original.

The app is a single Python file built with PySide6 (Qt): [`app/kandinsky_sr_app.py`](app/kandinsky_sr_app.py). Inference uses `KandinskyImageSRPipeline` from the upstream package.

## Credits

- **Model and pipeline**: [Kandinsky ImageSR 2.0](https://github.com/kandinskylab/kandinsky-image-sr) by Kandinsky Lab, MIT licence. Apple Silicon support by [@sammcj](https://github.com/sammcj).
- **Sample image**: the Kandinsky ImageSR 2.0 poster from the same repository, reduced to 480 × 270.
- **Mac app**: Alexis Corbineau, MIT licence. The model weights are not redistributed here; the installer downloads them from Hugging Face.
