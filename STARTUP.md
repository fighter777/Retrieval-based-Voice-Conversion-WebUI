# Startup Guide

This file documents the launch methods that are known to work in this fork.

## Paths

- Repository: `<repo_root>`
- Windows live venv: `<windows_live_venv>`
- WSL training/WebUI venv: `<repo_root>/.venvs/rvc-webui-wsl-py310`
- WSL distro: `Ubuntu-22.04`

## 1. Real-time GUI on Windows

Normal launcher:

```bat
<repo_root>\scripts\launch_rvc_live_gui.cmd
```

Debug launcher that keeps the console open:

```bat
<repo_root>\scripts\launch_rvc_live_gui_debug.cmd
```

Notes:

- The live GUI uses the Windows venv `rvc-live-py310`.
- Use the debug launcher if the GUI closes immediately or if you need the traceback.
- The live GUI was patched for:
  - Windows runtime compatibility
  - Fairseq / PyTorch compatibility
  - device sorting
  - basic preset saving
  - safer start/stop button states

## 2. WebUI in WSL

Recommended manual launch:

```powershell
wsl -d Ubuntu-22.04 sh -lc "cd <repo_root_wsl> && .venvs/rvc-webui-wsl-py310/bin/python infer-web.py --port 7897 --noautoopen"
```

Then open:

```text
http://127.0.0.1:7897
```

Notes:

- `--noautoopen` is recommended. It is more reliable under WSL.
- The WebUI can take some time to finish booting.
- Language selection is available in the WebUI header and is saved to:

```text
configs/inuse/webui_language.json
```

- Language changes apply on the next WebUI launch.

## 3. Training from Windows through WSL

Generic training command pattern:

```powershell
wsl -d Ubuntu-22.04 sh -lc "cd <repo_root_wsl> && .venvs/rvc-webui-wsl-py310/bin/python -u infer/modules/train/train.py -e <exp_name> -sr 40k -f0 1 -bs 1 -g 0 -te <total_epochs> -se 10 -pg assets/pretrained_v2/f0G40k.pth -pd assets/pretrained_v2/f0D40k.pth -l 0 -c 0 -sw 0 -v v2"
```

Example log monitoring:

```powershell
Get-Content <repo_root>\logs\<exp_name>\train_cli.out.log -Wait
```

## 4. Voicemeeter preset launcher

Preset launcher:

```powershell
<repo_root>\scripts\launch_rvc_voicemeeter.ps1
```

Default example preset:

- Host API: `Windows WASAPI`
- Input: `Voicemeeter Out B2 (VB-Audio Voicemeeter VAIO) (Windows WASAPI)`
- Output: `CABLE-D Input (VB-Audio Cable D) (Windows WASAPI)`
- Model: `assets/weights/<model>.pth`
- Index: `logs/<exp_name>/<index_file>.index`

Adjust the script if your device names change.

## 5. Environment files

Exact environment snapshots are stored in:

- `requirements.rvc-live-py310.freeze.txt`
- `requirements.rvc-webui-wsl-py310.freeze.txt`

These are the reference snapshots for rebuilding the environments that were actually used.

## 6. Required placeholders

Before using the commands above, replace:

- `<repo_root>` with the local Windows path of the repository
- `<repo_root_wsl>` with the matching WSL path
- `<windows_live_venv>` with the local Windows venv used for the live GUI

## 7. Placeholder reference

The values written between `<` and `>` are placeholders.
They are not commands by themselves. They must be replaced by your own values.

### `<repo_root>`

This is the folder where the project is stored on Windows.

Example:

```text
D:\projects\Retrieval-based-Voice-Conversion-WebUI
```

### `<repo_root_wsl>`

This is the same project folder, but seen from inside WSL/Linux.

If the project is on drive `D:` in Windows, it usually becomes:

```text
/mnt/d/projects/Retrieval-based-Voice-Conversion-WebUI
```

### `<windows_live_venv>`

This is the Windows virtual environment used to run the real-time GUI.

It usually points to a folder that contains:

- `Scripts\python.exe`
- installed Python packages

Example:

```text
D:\venvs\rvc-live-py310
```

### `<exp_name>`

This is the name of a training experiment.

It becomes the name of the folder created in:

```text
logs\<exp_name>
```

Examples:

```text
my_voice_test
speaker_a_v1
demo_40k
```

### `<total_epochs>`

This is the total number of training epochs.

An epoch is one full training pass over the dataset.

Examples:

```text
100
300
500
```

### `<model>`

This is the filename of the trained voice model, without inventing a path.

Example:

```text
my_voice_model
```

Which corresponds to:

```text
assets/weights/my_voice_model.pth
```

### `<index_file>`

This is the filename of the `.index` file generated for a model.

Example:

```text
added_IVF000_Flat_nprobe_1_my_voice_model_v2.index
```

## 8. Important notes

- The root `requirements.txt` is upstream-oriented and not enough on its own for this patched setup.
- The two freeze files above are the practical reference for rebuilds.
- The WebUI and the live GUI do not use the same environment.
- Training was fixed for single-GPU use in WSL. The working path is the WSL path, not the old Windows `py37` path.
