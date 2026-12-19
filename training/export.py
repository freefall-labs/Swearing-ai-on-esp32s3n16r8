"""Convert a trained model_<size>.pt into one int8 .bin file for the C runner / ESP32.

    python export.py model_300k.pt              -> model_300k.bin
    python export.py model_1m.pt out/bot.bin

File layout (little-endian, every array starts on a 4-byte boundary, int8 arrays on 16):

  header, 64 bytes (16 x 4-byte fields)
     0  magic        b"GBOT"
     4  version      2 (1 had no padding after the scales)
     8  dim          model width
    12  hidden       feed-forward width
    16  n_layers
    20  n_heads
    24  vocab        number of characters
    28  ctx          max sequence length
    32  group_size   int8 weights share one float scale per this many values
    36  n_chars      bytes in the character list (== vocab)
    40  norm_eps     float32
    44  rope_theta   float32
    48  data_offset  where the weights start
    52  file_size
    56  reserved     0
    60  reserved     0
  character list: n_chars bytes (index i = token i), zero padded to data_offset

  float32 rms_att[n_layers][dim], rms_ffn[n_layers][dim], rms_final[dim]
  quantized tensors, each stored as int8 q[rows*cols] then float32 scale[rows*cols/group_size],
  zero padded to 16 bytes so the ESP32-S3 can load 16 weights at once,
  grouped along each row (the input side of the matmul):
      emb [vocab][dim]                     (also used as the output layer)
      for each layer: wq, wk, wv, wo [dim][dim], w1 [hidden][dim], w2 [dim][hidden], w3 [hidden][dim]
"""
import struct
import sys
from array import array

import torch

from train import SIZES

MAGIC = b"GBOT"
VERSION = 2
NORM_EPS = 1e-5
ROPE_THETA = 10000.0


def pick_group(dim, hidden):
    for gs in (64, 32, 16):
        if dim % gs == 0 and hidden % gs == 0:
            return gs
    raise SystemExit(f"No group size of 64/32/16 divides dim={dim} and hidden={hidden}")


def quantize(w, gs):
    """Symmetric int8 per group of gs values along each row. Returns (int8 tensor, float scales, max error)."""
    g = w.float().reshape(-1, gs)
    scale = g.abs().amax(1) / 127.0
    q = torch.where(scale[:, None] > 0, torch.round(g / scale.clamp_min(1e-30)[:, None]), torch.zeros_like(g))
    q = q.clamp(-127, 127).to(torch.int8)
    err = (q.float() * scale[:, None] - g).abs().max().item()
    return q.flatten(), scale, err


def export(src, dst):
    ck = torch.load(src, map_location="cpu", weights_only=True)
    sd, chars, ctx = ck["model"], ck["chars"], ck["ctx"]
    cfg = SIZES[ck["size"]]                       # (width, layers, heads, hidden)
    n_heads = cfg[2]                              # heads can't be read from the weight shapes
    vocab, dim = sd["emb.weight"].shape
    n_layers = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    hidden = sd["blocks.0.w1.weight"].shape[0]
    if (dim, n_layers, hidden) != (cfg[0], cfg[1], cfg[3]):
        raise SystemExit(f"Weights don't match SIZES['{ck['size']}'] in train.py")
    if vocab != len(chars) or dim % n_heads or (dim // n_heads) % 2:
        raise SystemExit("Inconsistent vocab / head size")
    gs = pick_group(dim, hidden)

    floats = array("f")
    for name in ("n1", "n2"):
        for l in range(n_layers):
            floats.extend(sd[f"blocks.{l}.{name}.weight"].float().tolist())
    floats.extend(sd["norm.weight"].float().tolist())

    tensors = [("emb", sd["emb.weight"])]
    for l in range(n_layers):
        for w in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
            tensors.append((f"blocks.{l}.{w}", sd[f"blocks.{l}.{w}.weight"]))

    body = bytearray(floats.tobytes())
    worst = 0.0
    for name, w in tensors:
        q, s, err = quantize(w, gs)
        worst = max(worst, err / max(w.abs().max().item(), 1e-12))
        body += array("b", q.tolist()).tobytes()
        body += array("f", s.tolist()).tobytes()
        body += bytes(-len(body) % 16)

    cb = chars.encode("ascii")
    data_offset = (64 + len(cb) + 15) // 16 * 16
    file_size = data_offset + len(body)
    header = struct.pack("<4s9i2f4I", MAGIC, VERSION, dim, hidden, n_layers, n_heads, vocab, ctx, gs, len(cb),
                         NORM_EPS, ROPE_THETA, data_offset, file_size, 0, 0)
    assert len(header) == 64
    with open(dst, "wb") as f:
        f.write(header + cb + bytes(data_offset - 64 - len(cb)) + body)

    n = sum(p.numel() for p in sd.values())
    print(f"{src} -> {dst}")
    print(f"  size {ck['size']}: dim {dim}, hidden {hidden}, layers {n_layers}, heads {n_heads}, "
          f"vocab {vocab}, ctx {ctx}, group {gs}")
    print(f"  {n:,} weights, file {file_size:,} bytes ({file_size / 1024:.1f} KB)")
    print(f"  worst int8 rounding error: {worst * 100:.2f}% of a tensor's largest weight")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) == 3 else src.rsplit(".", 1)[0] + ".bin"
    export(src, dst)
