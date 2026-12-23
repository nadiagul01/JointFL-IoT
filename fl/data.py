"""CIFAR kept on the GPU as uint8; augmentation and batching run on-device (no DataLoader)."""
import numpy as np
import torch
import torch.nn.functional as F

STATS = {"cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
         "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))}


class Data:
    def __init__(self, name, root, device, synthetic=False, fold=None, k=5):
        self.name, self.in_ch = name, 3
        if name == "widar":
            return self._widar(root, device, synthetic, fold)
        if name == "uthar":
            return self._uthar(root, device, synthetic, fold)
        self.num_classes = 10 if name == "cifar10" else 100
        if synthetic:
            g = torch.Generator().manual_seed(0)
            period = torch.arange(self.num_classes).view(-1, 1, 1, 1) % 10 + 2   # learnable, shift-invariant:
            pattern = (torch.arange(32).view(1, 1, 1, 32) % period < period / 2) * 150.0   # stripe period = class

            def fake(n):
                y = torch.randint(0, self.num_classes, (n,), generator=g)
                return (pattern[y] + torch.randint(0, 100, (n, 3, 32, 32), generator=g)).to(torch.uint8), y
            (xtr, ytr), (xte, yte) = fake(2000), fake(500)
        else:
            import torchvision
            ds = getattr(torchvision.datasets, name.upper())
            to_t = lambda d: (torch.from_numpy(d.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(d.targets))
            (xtr, ytr), (xte, yte) = (to_t(ds(root, train=t, download=True)) for t in (True, False))
        if fold is not None:   # k-fold CV on the training set: fold `fold` is the test set, the rest is training data
            folds = kfold(ytr.numpy(), k)
            test = folds[fold]
            train = np.sort(np.concatenate([f for i, f in enumerate(folds) if i != fold]))
            (xtr, ytr), (xte, yte) = (xtr[train], ytr[train]), (xtr[test], ytr[test])
        self.xtr, self.ytr, self.xte, self.yte = (t.to(device) for t in (xtr, ytr, xte, yte))
        self.mean, self.std = (torch.tensor(s, device=device).view(1, 3, 1, 1) for s in STATS[name])

    def _widar(self, root, device, synthetic, fold):
        """Widar (Wi-Fi gesture recognition, FedAIoT benchmark): body-velocity-profile features of shape 22x20x20,
        9 gesture classes. Same preprocessing and train/test split as FedAIoT (loaders/widar.py): the per-user files
        are ordered by size, positions 0, 1, 2, 3 and 15 are the test users, the other 12 users are the training data
        (the test users are never seen in training). Prepare the files once with prepare_widar.py."""
        assert fold is None, "cross-validation folds are implemented for CIFAR only"
        self.num_classes, self.in_ch = 9, 22
        if synthetic:   # random class patterns with the Widar shape, for tests without the dataset
            g = torch.Generator().manual_seed(0)
            proto = torch.randn(9, 22, 20, 20, generator=g)

            def fake(n):
                y = torch.randint(0, 9, (n,), generator=g)
                return proto[y] + torch.randn(n, 22, 20, 20, generator=g), y
            (xtr, ytr), (xte, yte) = fake(2000), fake(500)
        else:
            (xtr, ytr), (xte, yte) = load_widar(root)
        self.xtr, self.ytr, self.xte, self.yte = (t.to(device) for t in (xtr, ytr, xte, yte))

    def _uthar(self, root, device, synthetic, fold):
        """UT-HAR (Wi-Fi CSI human activity recognition, Yousefi et al. 2017; FedAIoT and SenseFi benchmarks):
        CSI amplitude windows of shape 1x250x90 (250 packets x 3 antennas x 30 subcarriers), 7 activities.
        Processed SenseFi files: training set = X_train (3977), test set = X_val + X_test (996), as in SenseFi.
        Min-max scaling with the training-set minimum and maximum (SenseFi scales each file by its own min/max)."""
        assert fold is None, "cross-validation folds are implemented for CIFAR only"
        self.num_classes, self.in_ch = 7, 1
        if synthetic:   # class = stripe period along time (shift-invariant, learnable), UT-HAR shape, for tests
            g = torch.Generator().manual_seed(0)
            period = torch.arange(7).view(-1, 1, 1, 1) + 2
            proto = (torch.arange(250).view(1, 1, 250, 1) % period < period / 2).float().expand(7, 1, 250, 90) * 2

            def fake(n):
                y = torch.randint(0, 7, (n,), generator=g)
                return proto[y] + torch.randn(n, 1, 250, 90, generator=g), y
            (xtr, ytr), (xte, yte) = fake(2000), fake(500)
        else:
            (xtr, ytr), (xte, yte) = load_uthar(root)
        self.xtr, self.ytr, self.xte, self.yte = (t.to(device) for t in (xtr, ytr, xte, yte))

    def train_batch(self, idx):
        if self.name in ("widar", "uthar"):   # already scaled features, no image augmentation
            return self.xtr[idx], self.ytr[idx]
        x = augment(self.xtr[idx].float().div_(255))
        return (x - self.mean) / self.std, self.ytr[idx]

    def test_batches(self, size=None):
        # UT-HAR inputs are 1x250x90: 100 per batch keeps evaluation memory small (results do not depend on it)
        size = size or (100 if self.name == "uthar" else 1000)
        for i in range(0, len(self.yte), size):
            if self.name in ("widar", "uthar"):
                yield self.xte[i:i + size], self.yte[i:i + size]
            else:
                yield (self.xte[i:i + size].float().div_(255) - self.mean) / self.std, self.yte[i:i + size]


WIDAR_CLASSES = [0, 3, 7, 10, 12, 14, 15, 16, 19]   # the 9 gestures used by FedAIoT
WIDAR_TEST_POS = {0, 1, 2, 3, 15}                     # FedAIoT test users (positions after sorting by size)


def load_widar(root):
    """Load <root>/widar/federated/*.pkl (written by prepare_widar.py) exactly as FedAIoT's loaders/widar.py."""
    from pathlib import Path
    files = sorted(Path(root, "widar", "federated").glob("*.pkl"))
    if not files:
        raise FileNotFoundError(f"no Widar files in {Path(root, 'widar', 'federated')}: run  python3 prepare_widar.py")
    users = [torch.load(f, weights_only=False) for f in files]   # each: (X [n, 22*20*20 or 22x20x20], Y [n])
    users.sort(key=lambda u: len(u[1]))                          # FedAIoT orders the users by number of samples
    remap = {c: i for i, c in enumerate(WIDAR_CLASSES)}
    xs, ys = [[], []], [[], []]
    for pos, (x, y) in enumerate(users):
        y = np.asarray(y)
        keep = np.isin(y, WIDAR_CLASSES)
        x = (np.asarray(x, dtype=np.float32)[keep] - 0.0025) / 0.0119   # FedAIoT normalisation
        part = 1 if pos in WIDAR_TEST_POS else 0
        xs[part].append(x.reshape(-1, 22, 20, 20))
        ys[part].append(np.array([remap[int(v)] for v in y[keep]], dtype=np.int64))
    return tuple((torch.from_numpy(np.concatenate(xs[p])), torch.from_numpy(np.concatenate(ys[p]))) for p in (0, 1))


def load_uthar(root):
    """Load the processed UT-HAR files of SenseFi (github.com/xyanchen/WiFi-CSI-Sensing-Benchmark, dataset.py):
    <root>/UT_HAR/data/X_{train,val,test}.csv and <root>/UT_HAR/label/y_{train,val,test}.csv. Despite the .csv
    name these are NumPy files (SenseFi reads them with np.load)."""
    from pathlib import Path
    base = Path(root, "UT_HAR")

    def read(sub, name):
        f = base / sub / f"{name}.csv"
        if not f.exists():
            raise FileNotFoundError(f"{f} not found: put the SenseFi UT_HAR folder in {root} (see prepare_uthar.py)")
        with open(f, "rb") as fh:
            return np.load(fh)
    x = {s: read("data", f"X_{s}").reshape(-1, 1, 250, 90).astype(np.float32) for s in ("train", "val", "test")}
    y = {s: read("label", f"y_{s}").reshape(-1).astype(np.int64) for s in ("train", "val", "test")}
    lo, hi = x["train"].min(), x["train"].max()
    scale = lambda a: (a - lo) / (hi - lo)
    xtr, ytr = scale(x["train"]), y["train"]
    xte, yte = scale(np.concatenate([x["val"], x["test"]])), np.concatenate([y["val"], y["test"]])
    return (torch.from_numpy(xtr), torch.from_numpy(ytr)), (torch.from_numpy(xte), torch.from_numpy(yte))


def kfold(labels, k=5):
    """Stratified k folds (same class balance in every fold). Fixed permutation (seed 0), so a fold is
    the same set of images for every method, alpha and run."""
    rng = np.random.default_rng(0)
    folds = [[] for _ in range(k)]
    for c in range(int(labels.max()) + 1):
        for i, chunk in enumerate(np.array_split(rng.permutation(np.flatnonzero(labels == c)), k)):
            folds[i].extend(chunk.tolist())
    return [np.sort(np.array(f)) for f in folds]


def augment(x):
    """Random crop (pad 4) + horizontal flip, batched on-device."""
    b, ar = x.size(0), torch.arange(32, device=x.device)
    i, j = (torch.randint(0, 9, (b,), device=x.device) for _ in range(2))
    x = F.pad(x, (4, 4, 4, 4)).gather(2, (i[:, None] + ar)[:, None, :, None].expand(b, 3, 32, 40))
    x = x.gather(3, (j[:, None] + ar)[:, None, None, :].expand(b, 3, 32, 32))
    return torch.where(torch.rand(b, 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)


def dirichlet_split(labels, n_clients, alpha, seed, min_size=10):
    rng = np.random.default_rng([seed, 0])
    n_cls = int(labels.max()) + 1
    while True:
        parts = [[] for _ in range(n_clients)]
        for c in range(n_cls):
            idx = rng.permutation(np.flatnonzero(labels == c))
            cuts = (np.cumsum(rng.dirichlet([alpha] * n_clients)) * len(idx)).astype(int)[:-1]
            for p, chunk in zip(parts, np.split(idx, cuts)):
                p.extend(chunk.tolist())
        if min(map(len, parts)) >= min_size:
            return [np.array(p) for p in parts]
