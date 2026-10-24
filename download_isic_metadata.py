"""Download the demographic metadata used by run_fairness.py into <data_dir>/isic_metadata/.

  ISIC_2019_Training_Metadata.csv        official challenge file (age_approx, anatom_site_general, sex)
  ISIC2018_Task3_<Split>_metadata.csv     one row per image of the ISIC 2018 Task 3 collections,
                                          exported from the ISIC archive API (age_approx, sex, site,
                                          diagnosis, pixel size, attribution)

Usage: python download_isic_metadata.py [--data-dir ~/data/datasets] [--splits Test,Validation,Training]
Standard library only; the archive export of the training set (10,015 images) takes a few minutes.
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.request

API = "https://api.isic-archive.com/api/v2/images/search/"
ISIC2019_URL = "https://isic-challenge-data.s3.amazonaws.com/2019/ISIC_2019_Training_Metadata.csv"
COLLECTIONS = {"Test": 67, "Validation": 73, "Training": 66}     # "Challenge 2018: Task 3: <split>"
FIELDS = ["isic_id", "age_approx", "sex", "anatom_site_general", "anatom_site_1",
          "diagnosis_1", "diagnosis_3", "melanocytic", "pixels_x", "pixels_y",
          "image_type", "attribution"]
UA = {"User-Agent": "medical-fv/1.0 (https://github.com/lolyra/medical)"}


def get_json(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def fetch_collection(collection_id):
    url = f"{API}?collections={collection_id}&limit=100"
    rows = []
    while url:
        d = get_json(url)
        for im in d["results"]:
            c = im.get("metadata", {}).get("clinical", {})
            a = im.get("metadata", {}).get("acquisition", {})
            rows.append(dict(isic_id=im["isic_id"], age_approx=c.get("age_approx"), sex=c.get("sex"),
                             anatom_site_general=c.get("anatom_site_general"), anatom_site_1=c.get("anatom_site_1"),
                             diagnosis_1=c.get("diagnosis_1"), diagnosis_3=c.get("diagnosis_3"),
                             melanocytic=c.get("melanocytic"), pixels_x=a.get("pixels_x"), pixels_y=a.get("pixels_y"),
                             image_type=a.get("image_type"), attribution=im.get("attribution")))
        url = d.get("next")
        print(f"  {len(rows)} images", file=sys.stderr, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=os.path.join(os.environ["HOME"], "data", "datasets"))
    parser.add_argument("--splits", default="Test,Validation,Training")
    args = parser.parse_args()
    out_dir = os.path.join(args.data_dir, "isic_metadata")
    os.makedirs(out_dir, exist_ok=True)

    path = os.path.join(out_dir, "ISIC_2019_Training_Metadata.csv")
    if not os.path.exists(path):
        urllib.request.urlretrieve(ISIC2019_URL, path)
    print(f"{path}: {sum(1 for _ in open(path)) - 1} rows")

    for split in [s for s in args.splits.split(",") if s]:
        path = os.path.join(out_dir, f"ISIC2018_Task3_{split}_metadata.csv")
        if os.path.exists(path):
            print(f"{path}: exists, skipped")
            continue
        print(f"collection {COLLECTIONS[split]} (ISIC 2018 Task 3 {split})", file=sys.stderr)
        rows = fetch_collection(COLLECTIONS[split])
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        n_sex = sum(r["sex"] is not None for r in rows)
        n_age = sum(r["age_approx"] is not None for r in rows)
        print(f"{path}: {len(rows)} rows, sex recorded for {n_sex}, age for {n_age}")


if __name__ == "__main__":
    main()
