# Aggregation study: hybrid (RAFL) vs sync, simplified async and hybrid-tier (tick = hybrid vs that one)

| Hybrid vs | Average accuracy (16 settings) | Training time (16 settings) |
| --- | --- | --- |
| sync | ✅ 0, ≈ 16, ❌ 0 | ✅ 16, ≈ 0, ❌ 0 |
| async | ✅ 8, ≈ 8, ❌ 0 | ✅ 0, ≈ 0, ❌ 16 |
| tier | ✅ 2, ≈ 14, ❌ 0 | ✅ 16, ≈ 0, ❌ 0 |

| Setting | Hybrid | Sync | Async | Hybrid-tier | Time (s): hybrid / sync / async / hybrid-tier |
| --- | --- | --- | --- | --- | --- |
| CIFAR-10 LiteNet-S α 0.3 no dropout | 76.85 | 76.84 ≈ | 72.45 ✅ | 76.66 ≈ | 756 / 955 / 636 / 846 |
| CIFAR-10 LiteNet-S α 0.3 dropout | 76.50 | 76.82 ≈ | 72.35 ✅ | 76.28 ≈ | 756 / 955 / 636 / 846 |
| CIFAR-10 LiteNet-S α 0.6 no dropout | 78.24 | 78.21 ≈ | 74.99 ✅ | 78.38 ≈ | 756 / 955 / 636 / 846 |
| CIFAR-10 LiteNet-S α 0.6 dropout | 78.52 | 78.35 ≈ | 76.24 ✅ | 78.30 ≈ | 756 / 955 / 636 / 846 |
| CIFAR-10 LiteNet-L α 0.3 no dropout | 79.48 | 79.91 ≈ | 77.17 ✅ | 79.53 ≈ | 748 / 942 / 631 / 831 |
| CIFAR-10 LiteNet-L α 0.3 dropout | 79.57 | 79.79 ≈ | 77.14 ✅ | 79.33 ≈ | 748 / 942 / 631 / 831 |
| CIFAR-10 LiteNet-L α 0.6 no dropout | 81.69 | 81.69 ≈ | 80.30 ✅ | 81.27 ✅ | 748 / 942 / 631 / 831 |
| CIFAR-10 LiteNet-L α 0.6 dropout | 81.46 | 81.50 ≈ | 79.84 ✅ | 81.18 ✅ | 748 / 942 / 631 / 831 |
| CIFAR-100 LiteNet-S α 0.3 no dropout | 36.26 | 36.40 ≈ | 35.52 ≈ | 36.46 ≈ | 763 / 957 / 643 / 850 |
| CIFAR-100 LiteNet-S α 0.3 dropout | 36.32 | 36.42 ≈ | 36.09 ≈ | 35.99 ≈ | 763 / 957 / 643 / 850 |
| CIFAR-100 LiteNet-S α 0.6 no dropout | 38.63 | 39.23 ≈ | 39.02 ≈ | 38.47 ≈ | 763 / 957 / 643 / 850 |
| CIFAR-100 LiteNet-S α 0.6 dropout | 39.02 | 39.08 ≈ | 39.03 ≈ | 38.56 ≈ | 763 / 957 / 643 / 850 |
| CIFAR-100 LiteNet-L α 0.3 no dropout | 43.60 | 43.98 ≈ | 43.58 ≈ | 43.70 ≈ | 751 / 942 / 634 / 833 |
| CIFAR-100 LiteNet-L α 0.3 dropout | 43.83 | 43.90 ≈ | 43.54 ≈ | 43.59 ≈ | 751 / 942 / 634 / 833 |
| CIFAR-100 LiteNet-L α 0.6 no dropout | 46.10 | 45.93 ≈ | 46.04 ≈ | 45.93 ≈ | 751 / 942 / 634 / 833 |
| CIFAR-100 LiteNet-L α 0.6 dropout | 45.78 | 45.80 ≈ | 46.07 ≈ | 45.85 ≈ | 751 / 942 / 634 / 833 |

## Late updates per device tier (hybrid-tier runs, per run)

| Tier | Late with one 80th-percentile deadline | Late with per-tier deadlines |
| --- | --- | --- |
| weak | 5.1–8.1% | 24.9–25.5% |
| medium | 40.5–41.9% | 29.0–29.8% |
| strong | 15.1–18.3% | 28.0–29.1% |
