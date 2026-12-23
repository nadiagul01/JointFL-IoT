# Convergence and stability: AdaptiveFL → RAFL (lower is better in every column)

Target 1 = 55% (CIFAR-10) / 30% (CIFAR-100) average accuracy; target 2 = 70% / 40%.

| RAFL vs AdaptiveFL (✅ / ≈ / ❌) | Main study (16) | Cross-validation (4) |
| --- | --- | --- |
| Rounds to target 1 | 1 / 13 / 2 | 0 / 3 / 1 |
| Rounds to target 2 | 0 / 10 / 4 | 1 / 3 / 0 |
| Rounds to within 1 pt of final | 4 / 11 / 1 | 0 / 0 / 4 |
| Rounds to 95% of final | 3 / 13 / 0 | 1 / 1 / 2 |
| Tail std (pts) | 9 / 7 / 0 | 4 / 0 / 0 |
| Drops > 1 pt | 11 / 5 / 0 | 3 / 1 / 0 |
| Max drop (pts) | 9 / 7 / 0 | 4 / 0 / 0 |

| Study | Setting | Rounds to target 1 ↓ | Rounds to target 2 ↓ | Rounds to within 1 pt of final ↓ | Rounds to 95% of final ↓ | Tail std (pts) ↓ | Drops > 1 pt ↓ | Max drop (pts) ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Main | CIFAR-10 LiteNet-S α 0.3 no dropout | 133 → 137 ≈ | 327 → 320 ≈ | 697 → 727 ≈ | 490 → 507 ≈ | 1.27 → 1.07 ≈ | 23.0 → 20.0 ≈ | 6.60 → 4.31 ✅ |
| Main | CIFAR-10 LiteNet-S α 0.3 dropout | 147 → 133 ≈ | 380 → 377 ≈ | 683 → 693 ≈ | 520 → 510 ≈ | 1.97 → 1.09 ✅ | 30.0 → 20.3 ✅ | 9.81 → 4.88 ✅ |
| Main | CIFAR-10 LiteNet-S α 0.6 no dropout | 113 → 130 ❌ | 280 → 310 ❌ | 687 → 673 ≈ | 483 → 490 ≈ | 1.65 → 0.98 ≈ | 18.7 → 15.7 ≈ | 11.49 → 4.04 ✅ |
| Main | CIFAR-10 LiteNet-S α 0.6 dropout | 120 → 127 ≈ | 307 → 317 ≈ | 653 → 757 ❌ | 483 → 533 ≈ | 2.90 → 0.98 ≈ | 25.3 → 16.0 ✅ | 15.85 → 7.67 ≈ |
| Main | CIFAR-10 LiteNet-L α 0.3 no dropout | 103 → 100 ≈ | 220 → 227 ≈ | 673 → 653 ≈ | 490 → 423 ✅ | 1.24 → 1.52 ≈ | 22.7 → 20.7 ≈ | 14.41 → 7.20 ≈ |
| Main | CIFAR-10 LiteNet-L α 0.3 dropout | 113 → 107 ≈ | 260 → 233 ≈ | 673 → 627 ≈ | 490 → 450 ≈ | 2.11 → 1.11 ✅ | 29.7 → 19.0 ✅ | 9.63 → 5.71 ✅ |
| Main | CIFAR-10 LiteNet-L α 0.6 no dropout | 90 → 93 ≈ | 193 → 203 ≈ | 680 → 697 ≈ | 457 → 417 ✅ | 1.96 → 1.13 ≈ | 19.3 → 17.0 ≈ | 13.51 → 5.32 ≈ |
| Main | CIFAR-10 LiteNet-L α 0.6 dropout | 90 → 90 ≈ | 187 → 207 ❌ | 627 → 697 ≈ | 430 → 447 ≈ | 3.22 → 1.59 ≈ | 26.0 → 16.3 ✅ | 26.53 → 7.84 ✅ |
| Main | CIFAR-100 LiteNet-S α 0.3 no dropout | 523 → 543 ≈ | 980 (1 of 3 reached) → never – | 800 → 807 ≈ | 743 → 747 ≈ | 1.68 → 1.22 ✅ | 10.3 → 2.7 ✅ | 5.18 → 2.36 ≈ |
| Main | CIFAR-100 LiteNet-S α 0.3 dropout | 553 → 533 ≈ | never → never – | 807 → 797 ✅ | 777 → 757 ≈ | 1.71 → 1.30 ✅ | 14.3 → 4.7 ✅ | 4.92 → 1.90 ✅ |
| Main | CIFAR-100 LiteNet-S α 0.6 no dropout | 460 → 487 ❌ | 813 → 915 (2 of 3 reached) ❌ | 810 → 787 ✅ | 760 → 747 ≈ | 1.47 → 1.13 ✅ | 7.3 → 2.7 ✅ | 3.87 → 1.39 ✅ |
| Main | CIFAR-100 LiteNet-S α 0.6 dropout | 510 → 467 ✅ | 893 → 855 (2 of 3 reached) ❌ | 807 → 783 ✅ | 763 → 750 ≈ | 1.69 → 1.21 ✅ | 9.3 → 2.3 ✅ | 3.13 → 1.80 ≈ |
| Main | CIFAR-100 LiteNet-L α 0.3 no dropout | 350 → 357 ≈ | 557 → 590 ≈ | 797 → 757 ✅ | 720 → 687 ≈ | 1.34 → 1.24 ≈ | 10.0 → 8.7 ≈ | 4.41 → 2.69 ≈ |
| Main | CIFAR-100 LiteNet-L α 0.3 dropout | 377 → 357 ≈ | 597 → 587 ≈ | 790 → 773 ≈ | 703 → 697 ≈ | 1.78 → 1.07 ✅ | 15.0 → 5.7 ✅ | 7.32 → 2.19 ✅ |
| Main | CIFAR-100 LiteNet-L α 0.6 no dropout | 290 → 300 ≈ | 467 → 490 ≈ | 790 → 770 ≈ | 697 → 690 ≈ | 1.26 → 0.93 ✅ | 7.3 → 3.3 ✅ | 3.56 → 4.34 ≈ |
| Main | CIFAR-100 LiteNet-L α 0.6 dropout | 303 → 300 ≈ | 490 → 483 ≈ | 770 → 780 ≈ | 713 → 680 ✅ | 1.62 → 0.98 ✅ | 8.3 → 5.3 ✅ | 6.22 → 1.90 ✅ |
| CV | CIFAR-10 LiteNet-S α 0.3 dropout | 178 → 172 ≈ | 484 → 432 ✅ | 614 → 692 ❌ | 514 → 464 ✅ | 5.38 → 2.17 ✅ | 30.2 → 25.8 ✅ | 31.66 → 9.06 ✅ |
| CV | CIFAR-10 LiteNet-S α 0.6 dropout | 156 → 144 ≈ | 350 → 362 ≈ | 548 → 732 ❌ | 428 → 500 ❌ | 5.12 → 1.92 ✅ | 30.2 → 22.6 ✅ | 24.64 → 9.90 ✅ |
| CV | CIFAR-10 LiteNet-L α 0.3 dropout | 136 → 144 ≈ | 328 → 308 ≈ | 618 → 692 ❌ | 470 → 468 ≈ | 4.63 → 1.54 ✅ | 31.8 → 29.6 ≈ | 27.00 → 7.13 ✅ |
| CV | CIFAR-10 LiteNet-L α 0.6 dropout | 100 → 118 ❌ | 232 → 248 ≈ | 502 → 704 ❌ | 392 → 466 ❌ | 5.58 → 2.04 ✅ | 29.4 → 22.2 ✅ | 26.05 → 10.10 ✅ |
