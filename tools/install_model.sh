#!/usr/bin/env bash
# Install a training run's latest checkpoint as the mod's model: export ckpt_last.pt to ONNX (with the checks of
# train/export_onnx.py), copy model.onnx + model_meta.json to Models/<run>, and write the C# reference sample.
# CPU only, so it can run while training goes on (ckpt_last.pt is replaced atomically after each epoch).
#
# Usage (Git Bash, from the DiffusionMaps folder):
#   bash tools/install_model.sh <run name> [adjust]        e.g.  bash tools/install_model.sh v4_mdm 0.5
# Then point DiffusionMapsMod.ModelName at <run name> if it isn't already, rebuild (dotnet build DiffusionMaps.csproj
# -c 1.6) and check the C# sampler: tools/csharp_check/bin/Debug/net48/LayoutCheck.exe . --model <run name>
set -eu
run="$1"
adjust="${2:-0.5}"
proj_wsl="/mnt/f/SteamLibrary/steamapps/common/RimWorld/Mods/DiffusionMaps"
MSYS_NO_PATHCONV=1 wsl -d Ubuntu-22.04 --cd "$proj_wsl" -- bash -c "
set -e
export HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
cp runs/$run/ckpt_last.pt runs/$run/ckpt_install.pt
~/venvs/dm/bin/python -u train/export_onnx.py runs/$run/ckpt_install.pt --adjust $adjust 2>&1 | grep -v -i warning
mkdir -p Models/$run
cp runs/$run/model.onnx runs/$run/model_meta.json Models/$run/
~/venvs/dm/bin/python -u train/ort_reference.py Models/$run
python3 -c \"import json; m = json.load(open('Models/$run/model_meta.json')); print('installed Models/$run: epoch', m['epoch'], 'window', m['window'], 'adjust', m['adjust'])\"
rm runs/$run/ckpt_install.pt
"
