param(
    [int]$TotalEpochs = 300
)

$repoWsl = "/mnt/h/projet_perso/Retrieval-based-Voice-Conversion-WebUI"
$distro = "Ubuntu-22.04"
$exp = "nico"

$trainCommand = @"
cd $repoWsl
mkdir -p logs/$exp
: > logs/$exp/train_cli.out.log
: > logs/$exp/train_cli.err.log
exec .venvs/rvc-webui-wsl-py310/bin/python -u infer/modules/train/train.py \
  -e $exp \
  -sr 40k \
  -f0 1 \
  -bs 1 \
  -g 0 \
  -te $TotalEpochs \
  -se 10 \
  -pg assets/pretrained_v2/f0G40k.pth \
  -pd assets/pretrained_v2/f0D40k.pth \
  -l 0 \
  -c 0 \
  -sw 0 \
  -v v2 \
  > logs/$exp/train_cli.out.log 2> logs/$exp/train_cli.err.log
"@

Write-Host "Launching RVC training for $exp in WSL ($distro) with total epochs = $TotalEpochs..."

Start-Process -FilePath "wsl.exe" -ArgumentList @(
    "-d", $distro,
    "sh", "-lc", $trainCommand
)
