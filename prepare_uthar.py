#!/usr/bin/env python3
"""Check the UT-HAR dataset (Wi-Fi CSI human activity recognition, 7 activities) before training.

Get the data once (processed UT-HAR of the SenseFi benchmark, github.com/xyanchen/WiFi-CSI-Sensing-Benchmark):
  1. open https://drive.google.com/drive/folders/1R0R8SlVbLI1iUFQCzh_mH90H_4CW2iwt and download the UT_HAR item
  2. unzip it so that these files exist (the .csv files are NumPy files, as in SenseFi):
       data/UT_HAR/data/X_train.csv   data/UT_HAR/data/X_val.csv   data/UT_HAR/data/X_test.csv
       data/UT_HAR/label/y_train.csv  data/UT_HAR/label/y_val.csv  data/UT_HAR/label/y_test.csv
  3. python3 prepare_uthar.py        (prints the sizes and the samples per activity; nothing is written)
"""
import argparse

import numpy as np

from fl.data import load_uthar

ACTIVITIES = ["lie down", "fall", "walk", "pickup", "run", "sit down", "stand up"]   # SenseFi class order

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--root", default="./data")
    a = a.parse_args()
    (xtr, ytr), (xte, yte) = load_uthar(a.root)
    print(f"training set: {tuple(xtr.shape)}   test set (val + test): {tuple(xte.shape)}")
    for name, y in (("training", ytr.numpy()), ("test", yte.numpy())):
        counts = np.bincount(y, minlength=len(ACTIVITIES))
        print(f"{name} samples per activity:", dict(zip(ACTIVITIES, counts.tolist())))
    ok = len(ytr) == 3977 and len(yte) == 996 and xtr.shape[1:] == (1, 250, 90)
    print("OK: matches SenseFi (3977 training, 996 test samples, 1x250x90)" if ok else
          "WARNING: sizes differ from SenseFi (3977 training, 996 test, 1x250x90): check the files")
