"""Compare PyTorch (float32) and the C runner (int8 .bin) with randomness off.

    python compare_c.py 300k          uses model_300k.pt and model_300k.bin
"""
import os
import subprocess
import sys

import torch

from train import CHARS, CTX, STOI, encode, load

RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llm", "run.exe")

PROMPTS = [  # (mode, text)
    (0, "hello"), (0, "kya haal hai"), (0, "tera naam kya hai"), (0, "bhook lagi hai"),
    (0, "exam hai kal"), (0, "thanks bhai"), (0, "mausam kaisa hai"),
    (1, "time kya hua hai"), (1, "i love you"), (1, "joke sunao"), (1, "paise do"),
    (1, "wifi nahi chal raha"), (1, "mera laptop slow hai"), (1, "  Kahan Ho???  "),
    (2, "tu pagal hai"), (2, "bye"), (2, "chai bana do"), (2, "help karo"),
    (2, "tu robot hai"), (2, "game khelein"),
]


@torch.no_grad()
def greedy(m, text, mode):
    """train.py ask() with the random draw replaced by the most likely character."""
    m.eval()
    ids = [STOI[str(mode)]] + encode(text.lower().strip())[:60] + [0]
    start = len(ids)
    while len(ids) < CTX:
        nxt = m(torch.tensor([ids]))[0, -1].argmax().item()
        if nxt == 0:
            break
        ids.append(nxt)
    return "".join(CHARS[i] for i in ids[start:])


def main(size):
    m = load(size)
    torch_out = [greedy(m, t, mode) for mode, t in PROMPTS]
    stdin = "".join(f"{mode}\t{t}\n" for mode, t in PROMPTS)
    res = subprocess.run([RUN, f"model_{size}.bin", "--batch", "-t", "0"], input=stdin,
                         capture_output=True, text=True, check=True)
    c_out = res.stdout.split("\n")[:len(PROMPTS)]

    same = 0
    for i, ((mode, t), a, b) in enumerate(zip(PROMPTS, torch_out, c_out), 1):
        ok = a == b
        same += ok
        print(f"{i:2d}. mode {mode}  you: {t!r}")
        print(f"    pytorch: {a}")
        print(f"    c int8 : {b}   {'SAME' if ok else 'DIFFERENT'}")
    size_b = os.path.getsize(f"model_{size}.bin")
    print(f"\n{same}/{len(PROMPTS)} identical.  model_{size}.bin = {size_b:,} bytes ({size_b / 1024:.1f} KB)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "300k")
