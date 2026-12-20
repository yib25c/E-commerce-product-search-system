#!/usr/bin/env bash
# Download the fine-tuned models (bi-encoder + reranker, bf16, ~1.5 GB) from
# Google Drive into ./models next to this script. Download + unzip only.
set -euo pipefail
cd "$(dirname "$0")"

FILE_ID="1Ce434yon1Md4MjJo6FDikWnjUn77cVKZ"

gdown "https://drive.google.com/uc?id=${FILE_ID}" -O models.zip
mkdir -p models
python -m zipfile -e models.zip models/   # avoids depending on the unzip binary
rm -f models.zip
ls models