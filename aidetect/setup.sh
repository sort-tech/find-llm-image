#!/usr/bin/env bash
# Create .venv and download detector models. Usage: ./setup.sh [--trufor]
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/opt/homebrew/bin:/usr/local/bin:$PATH

[ -x .venv/bin/python ] || uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -r requirements.txt

mkdir -p models
for m in abacusai/Smaug-AI-Image-Detector Bombek1/ai-image-detector-siglip-dinov2 Ateeqq/ai-vs-human-image-detector; do
  [ -d "models/$(basename "$m")" ] || .venv/bin/hf download "$m" --local-dir "models/$(basename "$m")"
done

if [ "${1:-}" = "--trufor" ]; then
  # TruFor: research / non-commercial license (grip-unina). Not redistributed here.
  [ -d trufor ] || git clone --depth 1 https://github.com/grip-unina/TruFor.git trufor
  W=trufor/TruFor_train_test/pretrained_models/weights/trufor.pth.tar
  if [ ! -f "$W" ]; then
    curl -fL -o /tmp/TruFor_weights.zip https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip
    [ "$(md5 -q /tmp/TruFor_weights.zip 2>/dev/null || md5sum /tmp/TruFor_weights.zip | cut -d' ' -f1)" = 7bee48f3476c75616c3c5721ab256ff8 ]
    unzip -oq /tmp/TruFor_weights.zip -d trufor/TruFor_train_test/pretrained_models
  fi
fi
.venv/bin/python -c "import torch;print('torch', torch.__version__, 'mps', torch.backends.mps.is_available())"
