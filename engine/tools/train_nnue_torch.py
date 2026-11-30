#!/usr/bin/env python3
"""GPU (or CPU) trainer for the engine's 768 -> H (SCReLU) -> 1 NNUE; same loss and file format as
`train_nnue train`, but fast enough for millions of positions and wider nets.

  python train_nnue_torch.py --data 'chunks/*.txt.gz' data/train_v8_d10.txt.gz --hidden 128 --out nnue_h128.bin

Data: "FEN|white_cp" lines (plain or .gz). Loss: MSE between sigmoid(pred/400) and sigmoid(cp/400).
Export (little-endian, read by NnueNet::from_bytes; the engine derives H from the file size):
  w1 [768][H] i8 = round(w*64) | b1 [H] i16 = round(b*64) | w2 [H] i16 = round(w*64) | b2 i32 = round(b*64^3)
Weights are clamped during training so this quantization never saturates.
"""
import argparse, glob, gzip, os, struct, time

import numpy as np
import torch

PIECES = "pnbrqk"
PAD = 768
SCALE = 400.0
QA, QB = 64.0, 64.0


def fen_features(fen):
    """Active feature indices (color*6+piece)*64+sq, a1=0, as in the engine and the Rust trainer."""
    feats, rank, file = [], 7, 0
    for ch in fen.split(" ", 1)[0]:
        if ch == "/":
            rank, file = rank - 1, 0
        elif ch.isdigit():
            file += int(ch)
        else:
            color = 0 if ch.isupper() else 1
            feats.append((color * 6 + PIECES.index(ch.lower())) * 64 + rank * 8 + file)
            file += 1
    return feats


def load(patterns, cache=None):
    if cache and os.path.exists(cache):
        d = np.load(cache)
        print(f"loaded {len(d['y'])} positions from cache {cache}")
        return d["x"], d["y"]
    files = sorted({f for p in patterns for f in glob.glob(p)})
    assert files, f"no data files match {patterns}"
    xs, ys, t0 = [], [], time.time()
    for path in files:
        op = gzip.open if path.endswith(".gz") else open
        with op(path, "rt") as f:
            for line in f:
                fen, _, cp = line.strip().rpartition("|")
                if not fen:
                    continue
                feats = fen_features(fen)
                if len(feats) > 32:
                    continue
                xs.append(feats + [PAD] * (32 - len(feats)))
                ys.append(float(cp))
    x, y = np.array(xs, dtype=np.int16), np.array(ys, dtype=np.float32)
    print(f"parsed {len(y)} positions from {len(files)} files in {time.time() - t0:.0f}s")
    if cache:
        np.savez(cache, x=x, y=y)
    return x, y


def flip_map():
    """Colour-flip each feature: swap colours, mirror ranks (sq ^ 56)."""
    m = np.arange(PAD + 1, dtype=np.int64)
    for f in range(PAD):
        color, piece, sq = f // 384, (f % 384) // 64, f % 64
        m[f] = ((1 - color) * 6 + piece) * 64 + (sq ^ 56)
    return m


class Net(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.w1 = torch.nn.Embedding(PAD + 1, hidden, padding_idx=PAD)
        self.b1 = torch.nn.Parameter(torch.zeros(hidden))
        self.w2 = torch.nn.Parameter(torch.empty(hidden).uniform_(-0.15, 0.15))
        self.b2 = torch.nn.Parameter(torch.zeros(()))
        with torch.no_grad():
            self.w1.weight.uniform_(-0.12, 0.12)
            self.w1.weight[PAD].zero_()

    def forward(self, x):  # x: [B, 32] feature indices -> predicted cp
        h = self.b1 + self.w1(x).sum(1)
        a = h.clamp(0.0, 1.0).square()  # SCReLU, matches the engine's clamp(acc, 0, 64)^2
        return (a @ self.w2 + self.b2) * SCALE

    @torch.no_grad()
    def clamp_(self):  # keep every weight inside its quantized range (see module docstring)
        self.w1.weight.clamp_(-1.98, 1.98)
        self.w1.weight[PAD].zero_()
        self.b1.clamp_(-4.0, 4.0)
        self.w2.clamp_(-8.0, 8.0)
        self.b2.clamp_(-8.0, 8.0)


def loss_fn(pred, target):
    return ((torch.sigmoid(pred / SCALE) - torch.sigmoid(target / SCALE)) ** 2).mean()


def export(net, path):
    w1 = np.clip(np.round(net.w1.weight.detach().cpu().numpy()[:PAD] * QA), -127, 127).astype("<i1")
    b1 = np.clip(np.round(net.b1.detach().cpu().numpy() * QA), -32000, 32000).astype("<i2")
    w2 = np.clip(np.round(net.w2.detach().cpu().numpy() * QB), -32000, 32000).astype("<i2")
    b2 = int(round(float(net.b2) * QA * QA * QB))
    assert np.abs(w2.astype(np.int64)).sum() * 64 * 64 <= 2**31 - 1, "w2 too large for the engine's i32 output sum"
    with open(path, "wb") as f:
        f.write(w1.tobytes() + b1.tobytes() + w2.tobytes() + struct.pack("<i", b2))
    print(f"wrote {path} ({os.path.getsize(path)} bytes, hidden {len(b1)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="files or globs of FEN|cp lines (.txt / .txt.gz)")
    ap.add_argument("--hidden", type=int, default=128, help="multiple of 16: 64, 128, 256 ...")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)  # small batches train this net far better (sweep: 16384 -> 0.0065, 512 -> 0.0041 val)
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--cache", help="optional .npz cache of parsed features (skips FEN parsing next time)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    assert a.hidden % 16 == 0, "hidden must be a multiple of 16"
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    x, y = load(a.data, a.cache)
    perm = np.random.default_rng(a.seed).permutation(len(y))
    n_val = max(1, int(len(y) * a.val_frac))
    val, tr = perm[:n_val], perm[n_val:]
    fm = flip_map()
    # Training set = positions + colour-flipped twins (validation is not augmented, so no twin leaks into it)
    x_tr = np.concatenate([x[tr], fm[x[tr]].astype(np.int16)])
    y_tr = np.concatenate([y[tr], -y[tr]])
    X, Y = torch.from_numpy(x_tr.astype(np.int64)).to(dev), torch.from_numpy(y_tr).to(dev)
    Xv, Yv = torch.from_numpy(x[val].astype(np.int64)).to(dev), torch.from_numpy(y[val]).to(dev)
    print(f"device {dev} | train {len(Y)} (with flips) | val {len(Yv)} | hidden {a.hidden}")

    net = Net(a.hidden).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * ((len(Y) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    best, t0 = float("inf"), time.time()
    for ep in range(1, a.epochs + 1):
        net.train()
        order, tl = torch.randperm(len(Y), device=dev), 0.0
        for i in range(0, len(Y), a.batch):
            idx = order[i:i + a.batch]
            loss = loss_fn(net(X[idx]), Y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            net.clamp_()
            tl += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            pv = torch.cat([net(Xv[i:i + 65536]) for i in range(0, len(Yv), 65536)])
            vl, mae = loss_fn(pv, Yv).item(), (pv - Yv).abs().mean().item()
        if vl < best:
            best = vl
            export(net, a.out)
        print(f"epoch {ep:>3}/{a.epochs} | train {tl / len(Y):.5f} | val {vl:.5f} | val MAE {mae:.1f} cp | {time.time() - t0:.0f}s", flush=True)
    print(f"best val {best:.5f} -> {a.out}")


if __name__ == "__main__":
    main()
