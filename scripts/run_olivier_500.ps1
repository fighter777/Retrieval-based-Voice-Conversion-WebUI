param(
    [int]$TotalEpochs = 500
)

$repoWsl = "/mnt/h/projet_perso/Retrieval-based-Voice-Conversion-WebUI"
$distro = "Ubuntu-22.04"

$trainCommand = "cd $repoWsl && exec .venvs/rvc-webui-wsl-py310/bin/python -u infer/modules/train/train.py -e olivier -sr 40k -f0 1 -bs 1 -g 0 -te $TotalEpochs -se 10 -pg assets/pretrained_v2/f0G40k.pth -pd assets/pretrained_v2/f0D40k.pth -l 0 -c 0 -sw 0 -v v2"

Write-Host "Launching Olivier training in WSL ($distro) with total epochs = $TotalEpochs..."
Write-Host "The training resumes from the latest checkpoints in logs/olivier."

Start-Process -FilePath "wsl.exe" -ArgumentList @(
    "-d", $distro,
    "sh", "-lc", $trainCommand
)
