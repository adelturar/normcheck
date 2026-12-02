#!/bin/bash
# Скачивает официальные нормы РК из ЕГФНТД (new-shop.ksm.kz) в data/norms/
set -e
cd "$(dirname "$0")/.."
mkdir -p data/norms
curl -fL -o data/norms/SP_RK_4.04-106-2013.pdf \
  https://new-shop.ksm.kz/media/egfntd/ntdgo/SP_RK_4.04-106-2013.pdf   # Электрооборудование жилых и общественных зданий
curl -fL -o data/norms/SN_RK_4.04-07-2019.pdf \
  https://new-shop.ksm.kz/media/egfntd/ntdgo/4_04_07_2023.pdf          # Электротехнические устройства
echo "Готово: data/norms/"
