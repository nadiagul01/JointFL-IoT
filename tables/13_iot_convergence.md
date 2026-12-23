# IoT datasets: convergence and stability (lower is better in every column; tick = RAFL vs that method)

Same definitions as the CIFAR convergence table (5-evaluation moving average of average accuracy; tail = rounds 710-1000; drops counted from round 100). Rounds-to-target is not reported: no accuracy target is set for the IoT datasets.

## Widar: Rounds to within 1 pt of final ↓

| Setting | RAFL | AdaptiveFL | HeteroFL | FedCS | ScaleFL | Decoupled | FedAvg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LiteNet-S α 0.3 no dropout | **457** | 513 ≈ | 283 ❌ | 270 ❌ | 430 ≈ | 277 ❌ | 250 ❌ |
| LiteNet-S α 0.3 dropout | **480** | 473 ≈ | 317 ❌ | 283 ❌ | 500 ≈ | 340 ❌ | 370 ❌ |
| LiteNet-S α 0.6 no dropout | **540** | 517 ≈ | 247 ❌ | 273 ❌ | 447 ≈ | 217 ❌ | 247 ❌ |
| LiteNet-S α 0.6 dropout | **540** | 467 ≈ | 257 ❌ | 323 ❌ | 410 ❌ | 267 ❌ | 243 ❌ |
| LiteNet-L α 0.3 no dropout | **360** | 427 ✅ | 230 ❌ | 267 ❌ | 410 ≈ | 230 ❌ | 297 ❌ |
| LiteNet-L α 0.3 dropout | **333** | 363 ≈ | 267 ❌ | 270 ❌ | 440 ✅ | 267 ❌ | 357 ≈ |
| LiteNet-L α 0.6 no dropout | **400** | 317 ❌ | 233 ❌ | 230 ❌ | 313 ❌ | 163 ❌ | 277 ❌ |
| LiteNet-L α 0.6 dropout | **420** | 357 ≈ | 243 ❌ | 233 ❌ | 320 ❌ | 217 ❌ | 263 ❌ |

## Widar: Rounds to 95% of final ↓

| Setting | RAFL | AdaptiveFL | HeteroFL | FedCS | ScaleFL | Decoupled | FedAvg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LiteNet-S α 0.3 no dropout | **393** | 433 ≈ | 243 ❌ | 240 ❌ | 370 ≈ | 267 ❌ | 243 ❌ |
| LiteNet-S α 0.3 dropout | **390** | 413 ≈ | 283 ❌ | 263 ❌ | 397 ≈ | 307 ❌ | 293 ❌ |
| LiteNet-S α 0.6 no dropout | **467** | 373 ❌ | 217 ❌ | 233 ❌ | 350 ❌ | 200 ❌ | 223 ❌ |
| LiteNet-S α 0.6 dropout | **460** | 363 ❌ | 250 ❌ | 250 ❌ | 333 ❌ | 240 ❌ | 210 ❌ |
| LiteNet-L α 0.3 no dropout | **320** | 373 ✅ | 217 ❌ | 233 ❌ | 313 ≈ | 207 ❌ | 263 ❌ |
| LiteNet-L α 0.3 dropout | **307** | 317 ≈ | 233 ❌ | 237 ❌ | 350 ≈ | 227 ❌ | 327 ≈ |
| LiteNet-L α 0.6 no dropout | **310** | 277 ≈ | 200 ❌ | 213 ❌ | 240 ≈ | 153 ❌ | 220 ❌ |
| LiteNet-L α 0.6 dropout | **330** | 303 ❌ | 213 ❌ | 220 ❌ | 290 ≈ | 203 ❌ | 207 ❌ |

## Widar: Tail std (pts) ↓

| Setting | RAFL | AdaptiveFL | HeteroFL | FedCS | ScaleFL | Decoupled | FedAvg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LiteNet-S α 0.3 no dropout | **1.50** | 1.40 ≈ | 0.40 ❌ | 0.43 ❌ | 2.71 ✅ | 0.22 ❌ | 0.34 ❌ |
| LiteNet-S α 0.3 dropout | **1.52** | 2.09 ✅ | 0.43 ❌ | 0.72 ❌ | 3.51 ✅ | 0.26 ❌ | 0.41 ❌ |
| LiteNet-S α 0.6 no dropout | **1.33** | 1.61 ≈ | 0.30 ❌ | 0.38 ❌ | 1.80 ≈ | 0.23 ❌ | 0.27 ❌ |
| LiteNet-S α 0.6 dropout | **1.52** | 1.48 ≈ | 0.35 ❌ | 0.44 ❌ | 2.01 ✅ | 0.22 ❌ | 0.25 ❌ |
| LiteNet-L α 0.3 no dropout | **1.26** | 1.00 ❌ | 0.44 ❌ | 0.57 ❌ | 2.00 ✅ | 0.30 ❌ | 0.33 ❌ |
| LiteNet-L α 0.3 dropout | **1.28** | 1.56 ≈ | 0.51 ❌ | 0.62 ❌ | 2.79 ✅ | 0.33 ❌ | 0.44 ❌ |
| LiteNet-L α 0.6 no dropout | **1.03** | 0.89 ≈ | 0.35 ❌ | 0.39 ❌ | 1.50 ✅ | 0.24 ❌ | 0.28 ❌ |
| LiteNet-L α 0.6 dropout | **0.96** | 0.84 ≈ | 0.40 ❌ | 0.49 ❌ | 1.64 ✅ | 0.25 ❌ | 0.28 ❌ |

## Widar: Drops > 1 pt ↓

| Setting | RAFL | AdaptiveFL | HeteroFL | FedCS | ScaleFL | Decoupled | FedAvg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LiteNet-S α 0.3 no dropout | **28.7** | 29.7 ≈ | 15.0 ❌ | 16.0 ❌ | 36.0 ✅ | 9.7 ❌ | 12.0 ❌ |
| LiteNet-S α 0.3 dropout | **31.0** | 29.3 ≈ | 18.0 ❌ | 16.7 ❌ | 37.0 ✅ | 12.7 ❌ | 11.7 ❌ |
| LiteNet-S α 0.6 no dropout | **23.7** | 23.0 ≈ | 10.3 ❌ | 9.0 ❌ | 27.7 ✅ | 6.3 ❌ | 6.7 ❌ |
| LiteNet-S α 0.6 dropout | **25.7** | 32.0 ✅ | 13.7 ❌ | 12.0 ❌ | 32.0 ✅ | 9.0 ❌ | 10.0 ❌ |
| LiteNet-L α 0.3 no dropout | **28.7** | 28.0 ≈ | 13.0 ❌ | 16.7 ❌ | 33.0 ≈ | 7.3 ❌ | 11.7 ❌ |
| LiteNet-L α 0.3 dropout | **29.7** | 28.3 ❌ | 18.7 ❌ | 18.7 ❌ | 38.0 ✅ | 10.0 ❌ | 11.3 ❌ |
| LiteNet-L α 0.6 no dropout | **21.7** | 21.0 ≈ | 9.0 ❌ | 11.0 ❌ | 30.0 ✅ | 6.0 ❌ | 4.7 ❌ |
| LiteNet-L α 0.6 dropout | **24.3** | 23.0 ≈ | 14.3 ❌ | 12.3 ❌ | 30.7 ✅ | 7.3 ❌ | 5.3 ❌ |

## Widar: Max drop (pts) ↓

| Setting | RAFL | AdaptiveFL | HeteroFL | FedCS | ScaleFL | Decoupled | FedAvg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LiteNet-S α 0.3 no dropout | **5.56** | 7.07 ✅ | 4.57 ≈ | 7.68 ✅ | 13.71 ✅ | 4.57 ≈ | 3.70 ❌ |
| LiteNet-S α 0.3 dropout | **6.21** | 12.07 ✅ | 6.30 ≈ | 5.59 ≈ | 11.00 ✅ | 7.26 ≈ | 3.84 ❌ |
| LiteNet-S α 0.6 no dropout | **8.84** | 7.39 ≈ | 5.06 ❌ | 5.90 ≈ | 13.89 ≈ | 2.75 ❌ | 2.17 ❌ |
| LiteNet-S α 0.6 dropout | **6.53** | 7.82 ≈ | 4.79 ≈ | 6.61 ≈ | 16.16 ✅ | 5.40 ≈ | 2.87 ❌ |
| LiteNet-L α 0.3 no dropout | **7.49** | 7.76 ≈ | 6.07 ≈ | 8.46 ≈ | 12.73 ✅ | 6.08 ≈ | 4.32 ❌ |
| LiteNet-L α 0.3 dropout | **5.69** | 10.68 ✅ | 6.87 ≈ | 7.30 ≈ | 11.10 ✅ | 8.41 ≈ | 3.67 ❌ |
| LiteNet-L α 0.6 no dropout | **7.13** | 6.34 ≈ | 9.71 ≈ | 4.37 ≈ | 14.54 ≈ | 2.41 ❌ | 2.02 ❌ |
| LiteNet-L α 0.6 dropout | **5.99** | 6.91 ≈ | 5.70 ≈ | 5.08 ≈ | 13.38 ✅ | 3.34 ❌ | 2.40 ❌ |

## UT-HAR: Rounds to within 1 pt of final ↓

| Setting | RAFL | AdaptiveFL | HeteroFL | FedCS | ScaleFL | Decoupled | FedAvg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LiteNet-S α 0.3 no dropout | **810** | 787 ≈ | 760 ≈ | 763 ≈ | 777 ≈ | 760 ≈ | 463 ❌ |
| LiteNet-S α 0.3 dropout | **767** | 797 ≈ | 760 ≈ | 730 ≈ | 777 ≈ | 817 ✅ | 497 ❌ |
| LiteNet-S α 0.6 no dropout | **797** | 773 ≈ | 777 ≈ | 783 ≈ | 737 ≈ | 793 ≈ | 580 ❌ |
| LiteNet-S α 0.6 dropout | **820** | 803 ≈ | 757 ❌ | 790 ≈ | 760 ≈ | 793 ≈ | 590 ❌ |
| LiteNet-L α 0.3 no dropout | **790** | 737 ≈ | 747 ❌ | 743 ≈ | 747 ❌ | 807 ≈ | 527 ❌ |
| LiteNet-L α 0.3 dropout | **753** | 800 ✅ | 730 ≈ | 720 ❌ | 743 ≈ | 803 ≈ | 423 ❌ |
| LiteNet-L α 0.6 no dropout | **723** | 740 ≈ | 730 ≈ | 703 ≈ | 727 ≈ | 720 ≈ | 360 ❌ |
| LiteNet-L α 0.6 dropout | **700** | 727 ≈ | 733 ✅ | 713 ≈ | 737 ≈ | 690 ≈ | 463 ❌ |

## UT-HAR: Rounds to 95% of final ↓

| Setting | RAFL | AdaptiveFL | HeteroFL | FedCS | ScaleFL | Decoupled | FedAvg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LiteNet-S α 0.3 no dropout | **730** | 683 ≈ | 720 ≈ | 667 ❌ | 657 ≈ | 697 ≈ | 350 ❌ |
| LiteNet-S α 0.3 dropout | **687** | 717 ≈ | 707 ≈ | 670 ≈ | 683 ≈ | 753 ✅ | 403 ❌ |
| LiteNet-S α 0.6 no dropout | **663** | 643 ❌ | 647 ≈ | 637 ≈ | 623 ≈ | 650 ≈ | 490 ❌ |
| LiteNet-S α 0.6 dropout | **673** | 623 ❌ | 650 ≈ | 673 ≈ | 700 ≈ | 677 ≈ | 467 ❌ |
| LiteNet-L α 0.3 no dropout | **703** | 657 ❌ | 640 ❌ | 627 ❌ | 670 ≈ | 653 ≈ | 400 ❌ |
| LiteNet-L α 0.3 dropout | **667** | 647 ≈ | 663 ≈ | 623 ≈ | 717 ✅ | 700 ≈ | 330 ❌ |
| LiteNet-L α 0.6 no dropout | **607** | 580 ≈ | 563 ≈ | 530 ❌ | 600 ≈ | 607 ≈ | 287 ❌ |
| LiteNet-L α 0.6 dropout | **567** | 607 ≈ | 543 ≈ | 543 ≈ | 650 ✅ | 637 ≈ | 367 ❌ |

## UT-HAR: Tail std (pts) ↓

| Setting | RAFL | AdaptiveFL | HeteroFL | FedCS | ScaleFL | Decoupled | FedAvg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LiteNet-S α 0.3 no dropout | **3.30** | 4.66 ✅ | 3.76 ≈ | 4.92 ✅ | 5.11 ✅ | 4.29 ≈ | 2.35 ≈ |
| LiteNet-S α 0.3 dropout | **4.64** | 7.50 ✅ | 4.95 ≈ | 5.44 ≈ | 4.85 ≈ | 4.80 ≈ | 2.83 ❌ |
| LiteNet-S α 0.6 no dropout | **1.79** | 2.71 ≈ | 2.26 ≈ | 3.40 ✅ | 4.87 ✅ | 3.35 ✅ | 1.45 ≈ |
| LiteNet-S α 0.6 dropout | **2.80** | 3.93 ✅ | 4.06 ≈ | 2.49 ≈ | 4.49 ✅ | 4.40 ✅ | 1.76 ❌ |
| LiteNet-L α 0.3 no dropout | **2.39** | 3.47 ✅ | 4.81 ≈ | 6.19 ≈ | 4.22 ✅ | 3.91 ✅ | 2.13 ≈ |
| LiteNet-L α 0.3 dropout | **2.94** | 4.66 ≈ | 3.46 ≈ | 4.47 ✅ | 4.73 ✅ | 4.74 ✅ | 1.75 ❌ |
| LiteNet-L α 0.6 no dropout | **1.84** | 3.15 ≈ | 2.66 ≈ | 4.35 ≈ | 3.34 ✅ | 2.64 ≈ | 2.40 ≈ |
| LiteNet-L α 0.6 dropout | **1.98** | 3.00 ✅ | 4.26 ✅ | 5.19 ✅ | 3.64 ✅ | 4.29 ✅ | 2.57 ≈ |

## UT-HAR: Drops > 1 pt ↓

| Setting | RAFL | AdaptiveFL | HeteroFL | FedCS | ScaleFL | Decoupled | FedAvg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LiteNet-S α 0.3 no dropout | **28.3** | 31.0 ≈ | 32.0 ✅ | 27.3 ≈ | 32.7 ✅ | 32.3 ✅ | 27.0 ≈ |
| LiteNet-S α 0.3 dropout | **27.3** | 32.3 ✅ | 34.3 ✅ | 30.3 ≈ | 31.7 ≈ | 33.7 ✅ | 22.7 ≈ |
| LiteNet-S α 0.6 no dropout | **22.0** | 29.7 ✅ | 24.0 ✅ | 28.3 ✅ | 31.0 ✅ | 29.7 ✅ | 20.0 ≈ |
| LiteNet-S α 0.6 dropout | **23.3** | 32.3 ✅ | 29.7 ✅ | 27.3 ✅ | 31.0 ✅ | 30.7 ✅ | 23.0 ≈ |
| LiteNet-L α 0.3 no dropout | **25.7** | 29.3 ✅ | 30.7 ≈ | 27.3 ≈ | 32.3 ✅ | 32.7 ✅ | 24.7 ≈ |
| LiteNet-L α 0.3 dropout | **24.7** | 34.7 ✅ | 32.0 ✅ | 29.7 ✅ | 31.0 ✅ | 32.7 ✅ | 25.0 ≈ |
| LiteNet-L α 0.6 no dropout | **22.0** | 25.7 ≈ | 24.7 ≈ | 23.3 ≈ | 28.7 ✅ | 24.7 ≈ | 18.3 ≈ |
| LiteNet-L α 0.6 dropout | **23.0** | 30.3 ✅ | 25.0 ≈ | 23.3 ≈ | 29.3 ✅ | 27.0 ✅ | 22.0 ≈ |

## UT-HAR: Max drop (pts) ↓

| Setting | RAFL | AdaptiveFL | HeteroFL | FedCS | ScaleFL | Decoupled | FedAvg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LiteNet-S α 0.3 no dropout | **15.28** | 32.54 ✅ | 27.21 ≈ | 32.64 ✅ | 19.50 ≈ | 15.44 ≈ | 17.06 ≈ |
| LiteNet-S α 0.3 dropout | **18.05** | 34.47 ✅ | 22.42 ≈ | 22.11 ≈ | 19.89 ≈ | 14.72 ≈ | 18.55 ≈ |
| LiteNet-S α 0.6 no dropout | **8.11** | 16.09 ✅ | 19.06 ✅ | 18.24 ✅ | 25.72 ✅ | 16.50 ✅ | 16.44 ≈ |
| LiteNet-S α 0.6 dropout | **10.19** | 30.19 ✅ | 21.77 ✅ | 12.21 ≈ | 24.58 ✅ | 20.01 ✅ | 10.22 ≈ |
| LiteNet-L α 0.3 no dropout | **16.65** | 28.93 ≈ | 28.72 ✅ | 36.32 ✅ | 21.73 ≈ | 18.66 ≈ | 12.12 ≈ |
| LiteNet-L α 0.3 dropout | **11.99** | 20.98 ✅ | 15.54 ✅ | 25.26 ✅ | 18.02 ✅ | 12.95 ≈ | 14.74 ≈ |
| LiteNet-L α 0.6 no dropout | **17.72** | 22.25 ≈ | 24.71 ≈ | 35.13 ✅ | 23.97 ≈ | 17.28 ≈ | 16.57 ≈ |
| LiteNet-L α 0.6 dropout | **8.99** | 30.51 ✅ | 30.89 ✅ | 34.95 ✅ | 12.75 ≈ | 20.20 ✅ | 11.62 ≈ |
