"""Train the gaali bot at any size, then chat with it.

    python train.py 300k               train one size
    python train.py all                train 300k, 1m, 3m, 6m one after another
    python train.py 300k --steps 500   shorter run
    python train.py chat 300k          talk to a trained model
    python train.py compare            same questions to every trained model

Needs data.txt from make_data.py. Saves model_<size>.pt.
"""
import argparse
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

#        width, layers, heads, hidden
SIZES = {"300k": (80, 4, 4, 224), "1m": (128, 5, 4, 352),
         "3m": (208, 6, 8, 560), "6m": (288, 6, 8, 768)}
CHARS = "\n abcdefghijklmnopqrstuvwxyz0123456789,.?!'"   # fixed, so every model matches
STOI = {c: i for i, c in enumerate(CHARS)}
CTX = 160
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight


def rope(x, cos, sin):
    """Tells attention how far apart two characters are."""
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, heads, hidden):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.w1, self.w3 = nn.Linear(d, hidden, bias=False), nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        y = self.n1(x)
        q, k, v = (w(y).view(B, T, self.h, -1).transpose(1, 2) for w in (self.wq, self.wk, self.wv))
        y = F.scaled_dot_product_attention(rope(q, cos, sin), rope(k, cos, sin), v, is_causal=True)
        x = x + self.wo(y.transpose(1, 2).reshape(B, T, D))          # attention: look back
        y = self.n2(x)
        return x + self.w2(F.silu(self.w1(y)) * self.w3(y))          # feed-forward: think


class GaaliBot(nn.Module):
    """Same layer design as llama2.c, so it can be exported for the ESP32 later."""

    def __init__(self, d, layers, heads, hidden):
        super().__init__()
        self.emb = nn.Embedding(len(CHARS), d)
        self.blocks = nn.ModuleList(Block(d, heads, hidden) for _ in range(layers))
        self.norm = RMSNorm(d)
        hd = d // heads
        ang = torch.outer(torch.arange(CTX), 10000.0 ** (-torch.arange(0, hd, 2) / hd))
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)
        for n, p in self.named_parameters():
            if p.dim() == 2:
                last = n.endswith(("wo.weight", "w2.weight"))
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * layers) if last else 0.02)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, self.cos[:T], self.sin[:T])
        return F.linear(self.norm(x), self.emb.weight)


def encode(s):
    return [STOI[c] for c in s if c in STOI]


def load_data():
    if not os.path.exists("data.txt"):
        raise SystemExit("No data.txt here. Run: python make_data.py")
    lines = open("data.txt", encoding="ascii").read().splitlines()
    rows = [encode(f"{q}\n{a}\n")[:CTX + 1] for q, a in zip(lines[::2], lines[1::2])]
    x = torch.zeros(len(rows), CTX + 1, dtype=torch.long)
    y = torch.full((len(rows), CTX + 1), -1)                  # -1 = don't score this spot
    for i, r in enumerate(rows):
        x[i, :len(r)] = torch.tensor(r)
        start = r.index(0) + 1                                # only score the bot's reply
        y[i, start:len(r)] = torch.tensor(r[start:])
    width = max(map(len, rows))
    x, y = x[:, :width - 1], y[:, 1:width]
    cut = max(1, len(rows) // 20)                             # keep 5% aside as a test
    return x[cut:].to(DEV), y[cut:].to(DEV), x[:cut].to(DEV), y[:cut].to(DEV)


def loss_fn(m, x, y):
    return F.cross_entropy(m(x).flatten(0, 1).float(), y.flatten(), ignore_index=-1)


@torch.no_grad()
def ask(m, text, mode=2, temp=0.7, top_k=12):
    m.eval()
    ids = [STOI[str(mode)]] + encode(text.lower().strip())[:60] + [0]
    start = len(ids)
    while len(ids) < CTX:
        logits = m(torch.tensor([ids], device=DEV))[0, -1] / max(temp, 1e-3)
        logits[logits < logits.topk(top_k).values[-1]] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, -1), 1).item()
        if nxt == 0:
            break
        ids.append(nxt)
    return "".join(CHARS[i] for i in ids[start:])


def train(size, steps, batch):
    torch.manual_seed(1)
    xt, yt, xv, yv = load_data()
    m = GaaliBot(*SIZES[size]).to(DEV)
    n = sum(p.numel() for p in m.parameters())
    print(f"\n=== {size}: {n:,} weights, about {n / 1e6:.1f} MB in int8, on {DEV} ===")
    lr = 2e-3 if size in ("300k", "1m") else 1e-3
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.05)
    t0 = time.time()
    for s in range(steps + 1):
        warm = min(1, (s + 1) / 100)
        for g in opt.param_groups:
            g["lr"] = lr * warm * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / max(1, steps))))
        if s % max(1, steps // 10) == 0:
            m.eval()
            with torch.no_grad():
                v = sum(loss_fn(m, xv[i:i + 256], yv[i:i + 256]).item() for i in range(0, min(len(xv), 1024), 256))
                v /= len(range(0, min(len(xv), 1024), 256))
            print(f"step {s:5d}  test loss {v:.3f}  {time.time() - t0:4.0f}s  | hello -> {ask(m, 'hello')[:70]}")
        if s == steps:
            break
        m.train()
        pick = torch.randint(len(xt), (batch,), device=DEV)
        loss = loss_fn(m, xt[pick], yt[pick])                 # how wrong was it?
        opt.zero_grad(set_to_none=True)
        loss.backward()                                       # which way to nudge each weight?
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()                                            # nudge them
    torch.save({"size": size, "chars": CHARS, "ctx": CTX, "model": m.state_dict()}, f"model_{size}.pt")
    print(f"saved model_{size}.pt")


def load(size):
    path = f"model_{size}.pt"
    if not os.path.exists(path):
        raise SystemExit(f"No {path} yet. Run: python train.py {size}")
    m = GaaliBot(*SIZES[size]).to(DEV)
    m.load_state_dict(torch.load(path, map_location=DEV, weights_only=True)["model"])
    return m


def chat(size):
    m, mode = load(size), 2
    print("Type to chat. /0 polite, /1 taunts, /2 gaali, /q quit")
    while True:
        t = input("you: ").strip()
        if t == "/q":
            return
        if t in ("/0", "/1", "/2"):
            mode = int(t[1])
        elif t:
            print("bot:", ask(m, t, mode))


def compare():
    found = [s for s in SIZES if os.path.exists(f"model_{s}.pt")]
    if not found:
        raise SystemExit("No trained models yet. Run: python train.py all")
    models = {s: load(s) for s in found}
    for q in ["hello", "kya haal hai", "time kya hua hai", "mera laptop slow hai", "chai bana do", "tu robot hai"]:
        print(f"\nyou: {q}")
        for s, m in models.items():
            print(f"  {s:>4}: {ask(m, q)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=[*SIZES, "all", "chat", "compare"])
    p.add_argument("size", nargs="?", choices=list(SIZES), default="300k")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=128)
    a = p.parse_args()
    if a.what == "chat":
        chat(a.size)
    elif a.what == "compare":
        compare()
    else:
        for s in (SIZES if a.what == "all" else [a.what]):
            train(s, a.steps, a.batch)
