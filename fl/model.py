"""Width-sliceable CNNs as plain tensors. A submodel is a prefix slice of the full weights.
GroupNorm uses a fixed 4 channels/group and all widths are multiples of 4, so a channel is
normalised identically in every submodel (shared weights stay consistent).
Models: litenet (8 conv layers) and resnet20 (He et al. 2016 CIFAR ResNet-20: stem + 9 basic blocks,
parameter-free option-A shortcuts, so any prefix slice stays a valid residual network)."""
import torch
import torch.nn.functional as F

ARCHS = {"litenet": {"base": [32, 32, 64, 64, 128, 128, 128, 128], "pool": {1, 3, 5}, "stride": set(),
                     "resid": False, "exits": (3, 5)},
         "resnet20": {"base": [16] * 7 + [32] * 6 + [64] * 6, "pool": set(), "stride": {7, 13},
                      "resid": True, "exits": (6, 12)}}   # exits = end of stage 1 and 2 (ScaleFL)


def set_arch(name):
    """Select the model before building specs/methods (default litenet)."""
    global BASE, POOL, STRIDE, RESID, EXITS, FINAL
    a = ARCHS[name]
    BASE, POOL, STRIDE, RESID, EXITS = a["base"], a["pool"], a["stride"], a["resid"], a["exits"]
    FINAL = len(BASE) - 1


set_arch("litenet")
ORDER = ["S3", "S2", "S1", "M3", "M2", "M1", "L1"]   # increasing parameter count


def build_specs(width=1, r_m=0.66, r_s=0.4, starts=(1, 2, 3)):
    """Channel lists per model. Level k keeps the first `start` layers at full width."""
    base = [c * width for c in BASE]
    q4 = lambda c: max(4, round(c / 4) * 4)
    specs = {"L1": base}
    for tier, r in (("M", r_m), ("S", r_s)):
        for level, start in zip((3, 2, 1), starts):
            specs[f"{tier}{level}"] = [c if i < start else q4(c * r) for i, c in enumerate(base)]
    return specs


def init_params(ch, num_classes, heads, gen, in_ch=3):
    p, cin = {}, in_ch   # in_ch: 3 for CIFAR images, 22 for Widar features
    for i, c in enumerate(ch):
        p[f"c{i}"] = torch.randn(c, cin, 3, 3, generator=gen) * (2 / (cin * 9)) ** 0.5
        p[f"g{i}w"], p[f"g{i}b"], cin = torch.ones(c), torch.zeros(c), c
    for i in heads:
        bound = ch[i] ** -0.5
        p[f"h{i}w"] = (torch.rand(num_classes, ch[i], generator=gen) * 2 - 1) * bound
        p[f"h{i}b"] = (torch.rand(num_classes, generator=gen) * 2 - 1) * bound
    return p


def view(p, arch):
    """Prefix-slice views of `p` for arch = (channels, depth, heads)."""
    ch, depth, heads = arch
    out = {}
    for i in range(depth):
        cin = p["c0"].shape[1] if i == 0 else ch[i - 1]   # input channels of the data
        out[f"c{i}"], out[f"g{i}w"], out[f"g{i}b"] = p[f"c{i}"][:ch[i], :cin], p[f"g{i}w"][:ch[i]], p[f"g{i}b"][:ch[i]]
    for i in heads:
        out[f"h{i}w"], out[f"h{i}b"] = p[f"h{i}w"][:, :ch[i]], p[f"h{i}b"]
    return out


def forward(p, x, arch):
    """Returns logits of every head in `arch` (last = model output)."""
    ch, depth, heads = arch
    outs = []
    for i in range(depth):
        if not RESID or i == 0:
            x = F.relu(F.group_norm(F.conv2d(x, p[f"c{i}"], padding=1), ch[i] // 4, p[f"g{i}w"], p[f"g{i}b"]))
        elif i % 2 == 1:   # first conv of a basic block
            s = 2 if i in STRIDE else 1
            sc, h = x[:, :, ::s, ::s], F.relu(F.group_norm(F.conv2d(x, p[f"c{i}"], stride=s, padding=1),
                                                           ch[i] // 4, p[f"g{i}w"], p[f"g{i}b"]))
        else:              # second conv + option-A shortcut (subsample, then zero-pad or cut channels)
            h = F.group_norm(F.conv2d(h, p[f"c{i}"], padding=1), ch[i] // 4, p[f"g{i}w"], p[f"g{i}b"])
            sc = sc[:, :ch[i]] if sc.shape[1] >= ch[i] else F.pad(sc, (0, 0, 0, 0, 0, ch[i] - sc.shape[1]))
            x = F.relu(h + sc)
        if i in POOL:
            x = F.max_pool2d(x, 2)
        if i in heads:
            outs.append(F.linear(x.mean((2, 3)), p[f"h{i}w"], p[f"h{i}b"]))
    return outs


def num_params(p, arch):
    return sum(t.numel() for t in view(p, arch).values())


def nested(small, big):
    return all(s <= b for s, b in zip(small, big))
