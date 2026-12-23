#!/usr/bin/env python3
"""Download and prepare the Widar dataset (Wi-Fi gesture recognition) once, before running RAFL on it.

    pip install gdown
    python3 prepare_widar.py                 # writes data/widar/federated/<user>.pkl

Source and processing follow the FedAIoT benchmark (Alam et al., DMLR 2024; github.com/AIoT-MLSys-Lab/FedAIoT,
datasets/widar/download.py, Apache-2.0): the processed Widar3.0 body-velocity-profile (BVP) CSV files are downloaded
from FedAIoT's Google Drive file, and one file per user is written with all of that user's samples and labels.
Class selection, normalisation and the train/test user split are applied when the data is loaded (fl/data.py).
If the download is blocked, download Widardata.zip by hand from
https://drive.google.com/file/d/14vp4D8W0X2bDLpXnpP-U_VT9PIGkVf_4 and put it in data/widar/.
"""
import argparse
import glob
import os
import zipfile
from pathlib import Path

import numpy as np
import torch

FILE_ID = "14vp4D8W0X2bDLpXnpP-U_VT9PIGkVf_4"   # FedAIoT's Widardata.zip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./data", help="same folder as run.py --data")
    a = ap.parse_args()
    save = Path(a.root, "widar")
    save.mkdir(parents=True, exist_ok=True)
    zip_path = save / "Widardata.zip"
    if not zip_path.exists():
        import gdown
        gdown.download(id=FILE_ID, output=str(zip_path), quiet=False)
    if not (save / "Widardata").exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(save)
    files = sorted(glob.glob(str(save / "Widardata" / "*" / "*" / "*.csv")))
    assert files, f"no CSV files found under {save / 'Widardata'}"
    data = {}
    for i, f in enumerate(files):
        y = int(f.split(os.sep)[-2].split("-")[0]) - 1          # gesture label from the folder name
        assert y >= 0, f"negative label in {f}"
        user = int(f.split(os.sep)[-1].split("-")[0].replace("user", ""))
        d = data.setdefault(user, {"X": [], "Y": []})
        d["X"].append(np.genfromtxt(f, delimiter=","))
        d["Y"].append(y)
        if (i + 1) % 2000 == 0:
            print(f"read {i + 1}/{len(files)} files")
    out = save / "federated"
    out.mkdir(exist_ok=True)
    for user, d in sorted(data.items()):
        X, Y = np.array(d["X"]), np.array(d["Y"])
        torch.save((X, Y), out / f"{user}.pkl")
        print(f"user {user}: X {X.shape}, Y {Y.shape}")
    print(f"done: {len(data)} users in {out}")


if __name__ == "__main__":
    main()
