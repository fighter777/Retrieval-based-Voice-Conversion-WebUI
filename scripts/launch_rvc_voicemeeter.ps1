param(
    [string]$InputDevice = "Voicemeeter Out B2 (VB-Audio Voicemeeter VAIO) (Windows WASAPI)",
    [string]$OutputDevice = "CABLE-D Input (VB-Audio Cable D) (Windows WASAPI)",
    [string]$HostApi = "Windows WASAPI",
    [string]$ModelPath = "H:\projet_perso\Retrieval-based-Voice-Conversion-WebUI\assets\weights\olivier.pth",
    [string]$IndexPath = "H:\projet_perso\Retrieval-based-Voice-Conversion-WebUI\logs\olivier\added_IVF159_Flat_nprobe_1_olivier_v2.index"
)

$repo = "H:\projet_perso\Retrieval-based-Voice-Conversion-WebUI"
$python = "H:\projet_perso\venvs\Retrieval-based-Voice-Conversion-WebUI\rvc-live-py310\Scripts\pythonw.exe"
$configDir = Join-Path $repo "configs\inuse"
$configPath = Join-Path $configDir "config.json"

if (-not (Test-Path $python)) {
    throw "Python introuvable: $python"
}

if (-not (Test-Path $ModelPath)) {
    throw "Modele introuvable: $ModelPath"
}

if (-not (Test-Path $IndexPath)) {
    throw "Index introuvable: $IndexPath"
}

New-Item -ItemType Directory -Force -Path $configDir | Out-Null

$config = [ordered]@{
    pth_path            = $ModelPath
    index_path          = $IndexPath
    sg_hostapi          = $HostApi
    sg_wasapi_exclusive = $false
    sg_input_device     = $InputDevice
    sg_output_device    = $OutputDevice
    sr_type             = "sr_model"
    threhold            = -55
    pitch               = 0
    formant             = 0.0
    index_rate          = 0.3
    rms_mix_rate        = 0.0
    block_time          = 0.2
    crossfade_length    = 0.08
    extra_time          = 2.0
    n_cpu               = 4
    f0method            = "rmvpe"
    use_jit             = $false
    use_pv              = $false
}

$config | ConvertTo-Json -Depth 3 | Set-Content -Path $configPath -Encoding UTF8

Start-Process -FilePath $python -ArgumentList "gui_v1.py" -WorkingDirectory $repo
