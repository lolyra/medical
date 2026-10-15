#!/bin/bash
# External test sets for E11.  Idempotent; each block skips when its marker exists.
#   isic2019   ISIC 2019 training set (9.8 GB zip + ground truth + metadata), public S3
#   covidctset COVID-CTset part 1 (3.7 GB RAR, figshare); needs unrar or 7z with RAR support
# Usage: download_external.sh [isic2019] [covidctset]   (default: both)
set -u
DATA=${DATA_DIR:-$HOME/data/datasets}
WHAT=${*:-"isic2019 covidctset"}
mkdir -p "$DATA"

dl() {  # url dest
  [ -s "$2" ] && return 0
  curl -L --retry 5 --retry-delay 20 -C - -o "$2.part" "$1" && mv "$2.part" "$2"
}

for w in $WHAT; do
  case $w in
    isic2019)
      D=$DATA/isic2019; mkdir -p "$D"
      if [ -f "$D/.done" ]; then echo "isic2019 present"; continue; fi
      dl https://isic-challenge-data.s3.amazonaws.com/2019/ISIC_2019_Training_GroundTruth.csv "$D/ISIC_2019_Training_GroundTruth.csv" || { echo "isic2019 GT download failed"; continue; }
      dl https://isic-challenge-data.s3.amazonaws.com/2019/ISIC_2019_Training_Metadata.csv "$D/ISIC_2019_Training_Metadata.csv" || true
      dl https://isic-challenge-data.s3.amazonaws.com/2019/ISIC_2019_Training_Input.zip "$D/ISIC_2019_Training_Input.zip" || { echo "isic2019 zip download failed"; continue; }
      (cd "$D" && unzip -q -o ISIC_2019_Training_Input.zip && rm -f ISIC_2019_Training_Input.zip) || { echo "isic2019 unzip failed"; continue; }
      n=$(ls "$D/ISIC_2019_Training_Input" | wc -l); echo "isic2019 images: $n"
      [ "$n" -gt 20000 ] && touch "$D/.done"
      ;;
    covidctset)
      D=$DATA/covidctset; mkdir -p "$D"
      if [ -f "$D/.done" ]; then echo "covidctset present"; continue; fi
      if ! command -v unrar >/dev/null && ! command -v 7z >/dev/null; then
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq unrar >/dev/null 2>&1 || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq p7zip-full p7zip-rar >/dev/null 2>&1 || true
      fi
      if ! command -v unrar >/dev/null && ! command -v 7z >/dev/null; then echo "covidctset: no RAR extractor available, skipped"; continue; fi
      dl https://ndownloader.figshare.com/files/26233586 "$D/part1.rar" || { echo "covidctset download failed"; continue; }
      (cd "$D" && { unrar x -o+ -idq part1.rar >/dev/null 2>&1 || 7z x -y part1.rar >/dev/null 2>&1; }) || { echo "covidctset extraction failed"; continue; }
      n=$(find "$D" -type f \( -iname '*.tif' -o -iname '*.tiff' -o -iname '*.png' \) | wc -l); echo "covidctset images: $n"
      [ "$n" -gt 100 ] && touch "$D/.done" && rm -f "$D/part1.rar"
      ;;
  esac
done
