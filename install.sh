#!/usr/bin/env bash
# Kandinsky SR: one-shot installer for Apple Silicon Macs.
# Creates a Python env, downloads the model weights (~8 GB) and builds
# "Kandinsky SR.app" in ~/Applications.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
ENGINE_REF="3c12ecb93e23360d36f4634707d81967016d54e7"   # kandinskylab/kandinsky-image-sr, MPS support merged
MODEL_REPO="kandinskylab/Kandinsky-ImageSR-2.0"
MODEL_REV="44f95143faaac940723baba66e82ad01e8f0cba7"     # BF16 release
MODEL_DIR="$ROOT/models/imagesr-bf16"
APP="${KSR_APP_PATH:-$HOME/Applications/Kandinsky SR.app}"

[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || { echo "Needs a Mac with Apple Silicon (M1 or later)."; exit 1; }
command -v uv >/dev/null || { echo "Needs uv: brew install uv"; exit 1; }

echo "→ Python environment"
uv venv --allow-existing --python 3.12 .venv
uv pip install --python .venv/bin/python \
  "kandinsky-image-sr @ git+https://github.com/kandinskylab/kandinsky-image-sr@${ENGINE_REF}" \
  PySide6 pyobjc-framework-Cocoa

if [[ -f "$MODEL_DIR/model_index.json" ]]; then
  echo "→ Model already present, skipping download"
else
  echo "→ Downloading model weights (~8 GB)"
  .venv/bin/hf download "$MODEL_REPO" model_index.json \
    transformer/config.json transformer/diffusion_pytorch_model.safetensors \
    vae/config.json vae/diffusion_pytorch_model.safetensors \
    --revision "$MODEL_REV" --local-dir "$MODEL_DIR"
fi

echo "→ Building $APP"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp app/KandinskySR.icns "$APP/Contents/Resources/"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Kandinsky SR</string>
  <key>CFBundleDisplayName</key><string>Kandinsky SR</string>
  <key>CFBundleIdentifier</key><string>local.kandinsky-sr</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>KandinskySR</string>
  <key>CFBundleIconFile</key><string>KandinskySR</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>CFBundleDocumentTypes</key>
  <array>
    <dict>
      <key>CFBundleTypeName</key><string>Image</string>
      <key>CFBundleTypeRole</key><string>Viewer</string>
      <key>LSHandlerRank</key><string>Alternate</string>
      <key>LSItemContentTypes</key>
      <array><string>public.image</string><string>public.folder</string></array>
    </dict>
  </array>
</dict>
</plist>
PLIST
cat > "$APP/Contents/MacOS/KandinskySR" <<LAUNCH
#!/bin/bash
exec "$ROOT/.venv/bin/python" "$ROOT/app/kandinsky_sr_app.py" "\$@" >>"\$HOME/Library/Logs/KandinskySR.log" 2>&1
LAUNCH
chmod +x "$APP/Contents/MacOS/KandinskySR"
echo "✓ Done. Open $APP or drop images on its icon."
