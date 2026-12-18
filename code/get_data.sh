#!/bin/bash
# Fetch the ten public 8-GPU node traces (Elsayed et al., Sci Data 2026) used by tierB.py.
# Source: https://github.com/Ahmed-Elsayed95/High-resolution-AI-Data-Center-Training-Workloads-Dataset (commit f7f8d62)
# Dataset DOI: 10.6084/m9.figshare.31654879 . Files are ~1.9 GB in total; only Node_Dataset is needed.
set -e
cd "$(dirname "$0")"
git clone --depth 1 https://github.com/Ahmed-Elsayed95/High-resolution-AI-Data-Center-Training-Workloads-Dataset ghdata
mkdir -p aidc_data; D=ghdata/Node_Dataset
while IFS= read -r line; do
  case "$line" in *"->"*) n=$(echo "$line" | cut -d' ' -f1); p=$(echo "$line" | sed 's/.*-> //'); ln -sf "$PWD/$D/$p" "aidc_data/$n";; esac
done < aidc_data_manifest.txt
ls -la aidc_data
