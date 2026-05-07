#!/bin/sh
set -eu

cd /mnt/h/projet_perso/Retrieval-based-Voice-Conversion-WebUI

mkdir -p logs/olivier
rm -f logs/olivier/train_cli.out.log logs/olivier/train_cli.err.log

exec .venvs/rvc-webui-wsl-py310/bin/python -u infer/modules/train/train.py \
  -e olivier \
  -sr 40k \
  -f0 1 \
  -bs 1 \
  -g 0 \
  -te 500 \
  -se 10 \
  -pg assets/pretrained_v2/f0G40k.pth \
  -pd assets/pretrained_v2/f0D40k.pth \
  -l 0 \
  -c 0 \
  -sw 0 \
  -v v2
