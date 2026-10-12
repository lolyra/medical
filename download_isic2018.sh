#!/bin/bash
# Download the official ISIC2018 Task 3 splits into $DATA_DIR/isic2018.
# Usage: ./download_isic2018.sh [DATA_DIR]   (default: ~/data/datasets)
set -e
DATA_DIR=${1:-$HOME/data/datasets}
DEST=$DATA_DIR/isic2018
BASE=https://isic-challenge-data.s3.amazonaws.com/2018
mkdir -p "$DEST"
cd "$DEST"
for f in ISIC2018_Task3_Training_Input ISIC2018_Task3_Training_GroundTruth \
         ISIC2018_Task3_Validation_Input ISIC2018_Task3_Validation_GroundTruth \
         ISIC2018_Task3_Test_Input ISIC2018_Task3_Test_GroundTruth; do
  if [ -d "$f" ]; then echo "$f already present"; continue; fi
  if [ ! -s "$f.zip" ]; then
    echo "downloading $f.zip"
    curl -sSL -o "$f.zip" "$BASE/$f.zip"
  fi
  unzip -q -o "$f.zip" -d "$DEST"
  rm -f "$f.zip"
done
# sanity
echo "train images: $(ls ISIC2018_Task3_Training_Input/*.jpg | wc -l) (expected 10015)"
echo "val images:   $(ls ISIC2018_Task3_Validation_Input/*.jpg | wc -l) (expected 193)"
echo "test images:  $(ls ISIC2018_Task3_Test_Input/*.jpg | wc -l) (expected 1512)"
