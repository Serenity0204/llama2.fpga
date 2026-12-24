#!/usr/bin/env python3
"""Quantize a llama2.c FP32 checkpoint into the full-integer LQI8 format.

The output is an LMDL image: a 32-byte descriptor (magic, size, checksum, name)
followed by the LQI8 model, ready to be uploaded to the board's DDR model region.
Every array starts on a 16-byte boundary so the NPU can stream it with 128-bit
AXI beats.

Each weight matrix is a sequence of row records that the NPU streams in one
pass (see tensor.h, QMatrix):
  [16 B header: int32 m, int32 s, 8 zero bytes]
  [int4 only: one uint8 scale per 2^gshift weights, padded to 16 B]
  [weights: int8, or int4 two per byte (even index in the low nibble)]
Rows are zero-padded to a multiple of 32 columns. int8 rows use one scale per
row; int4 rows add a uint8 scale per group, so the row's integer dot product
is sum_g scale_g * sum_{k in g} q[k] * x[k]. The row requantizer (m, s) folds
the row, input and output scales.

Activations use static per-tensor scales calibrated by running the FP32 model
on text it generates itself. Every scale is folded into integer
(multiplier, shift) pairs and every nonlinearity into a lookup table, so the
firmware never touches float.
"""

import argparse
import math
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "llama2"
MODEL_DIR = ASSETS / "tinyllamas"

IMAGE_MAGIC = b"LMDL"
IMAGE_VERSION = 1
MAGIC = b"LQI8"
VERSION = 4
ALIGN = 16
COL_ALIGN = 32
EXP_STEPS = 64  # LUT entries per unit of the softmax exponent
EXP_SIZE = 16 * EXP_STEPS
ROPE_BITS = 14
NORM_BITS = 16  # rmsnorm computes x / rms in Q16 before the per-channel requantize
PROB_BITS = 15  # softmax probabilities are Q15

CALIBRATION_PROMPTS = [
    "", "Once upon a time", "One day", "Lily and Tom", "The little dog",
    "There was a big tree", "Sam wanted to", "Mom said", "The sun was",
    "A girl named Sue", "In the park", "The cat and the bird", "Ben had a toy",
    "It was a rainy day", "The king", "Max found a box", "They went to the sea",
    "The boy was sad", "Anna liked to sing", "At night",
]
TEST_PROMPTS = [
    "Once upon a time", "Lily wanted to play", "The little bird", "Tom and his dog",
    "One day, a girl",
]
CALIBRATION_STEPS = 256
TEST_STEPS = 128


# ---------------------------------------------------------------------------
# FP32 model (mirrors llama2.c run.c)

class Model:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        dim, hidden, layers, heads, kv_heads, vocab, seq = struct.unpack("7i", raw[:28])
        self.shared = vocab > 0
        self.dim, self.hidden, self.layers = dim, hidden, layers
        self.heads, self.kv_heads, self.vocab, self.seq = heads, kv_heads, abs(vocab), seq
        self.head_size = dim // heads
        self.kv_dim = self.head_size * kv_heads
        data = np.frombuffer(raw, dtype=np.float32, offset=28)
        dtype = np.float64 if len(raw) < (64 << 20) else np.float32
        off = 0

        def take(*shape):
            nonlocal off
            n = int(np.prod(shape))
            out = data[off:off + n].reshape(shape).astype(dtype)
            off += n
            return out

        L, D, H, KV = layers, dim, hidden, self.kv_dim
        self.emb = take(self.vocab, D)
        self.rms_att = take(L, D)
        self.wq = take(L, D, D)
        self.wk = take(L, KV, D)
        self.wv = take(L, KV, D)
        self.wo = take(L, D, D)
        self.rms_ffn = take(L, D)
        self.w1 = take(L, H, D)
        self.w2 = take(L, D, H)
        self.w3 = take(L, H, D)
        self.rms_final = take(D)
        off += seq * self.head_size  # legacy freq_cis_real / imag
        self.wcls = self.emb if self.shared else take(self.vocab, D)

    def run(self, tokens, steps, rng=None, temperature=0.0, stats=None):
        """Feed `tokens`, then generate until `steps` positions; return all tokens."""
        D, hs, KV = self.dim, self.head_size, self.kv_dim
        kv_mul = self.heads // self.kv_heads
        kc = np.zeros((self.layers, self.seq, KV))
        vc = np.zeros((self.layers, self.seq, KV))
        freqs = 1.0 / np.power(10000.0, np.arange(0, hs, 2) / hs)
        out = list(tokens)
        token = out[0]
        rec = stats.record if stats else (lambda *a: None)

        for pos in range(steps):
            x = self.emb[token].copy()
            rec("res", None, x)
            ang = pos * freqs
            cos, sin = np.cos(ang), np.sin(ang)
            for l in range(self.layers):
                xb = rmsnorm(x, self.rms_att[l])
                rec("xb_att", l, xb)
                q = self.wq[l] @ xb
                k = self.wk[l] @ xb
                v = self.wv[l] @ xb
                rec("q16", l, q)
                rec("k16", l, k)
                rec("v8", l, v)
                q = rope(q, cos, sin, hs)
                k = rope(k, cos, sin, hs)
                rec("q8", l, q)
                rec("k8", l, k)
                kc[l, pos], vc[l, pos] = k, v
                ao = np.zeros(D)
                for h in range(self.heads):
                    kvo = (h // kv_mul) * hs
                    qh = q[h * hs:(h + 1) * hs]
                    sc = kc[l, :pos + 1, kvo:kvo + hs] @ qh / math.sqrt(hs)
                    p = np.exp(sc - sc.max())
                    p /= p.sum()
                    ao[h * hs:(h + 1) * hs] = p @ vc[l, :pos + 1, kvo:kvo + hs]
                rec("ao", l, ao)
                x = x + self.wo[l] @ ao
                rec("res", None, x)
                xb = rmsnorm(x, self.rms_ffn[l])
                rec("xb_ffn", l, xb)
                h1 = self.w1[l] @ xb
                h3 = self.w3[l] @ xb
                rec("h1", l, h1)
                rec("h3", l, h3)
                hp = silu(h1) * h3
                rec("hp", l, hp)
                x = x + self.w2[l] @ hp
                rec("res", None, x)
            xf = rmsnorm(x, self.rms_final)
            rec("xfin", None, xf)
            logits = self.wcls @ xf
            rec("logits", None, logits)

            if pos + 1 < len(out):
                token = out[pos + 1]
                continue
            if temperature > 0:
                p = np.exp((logits - logits.max()) / temperature)
                token = int(rng.choice(len(p), p=p / p.sum()))
            else:
                token = int(np.argmax(logits))
            if token in (1, 2):
                break
            out.append(token)
        return out


def rmsnorm(x, w):
    return w * x / np.sqrt(np.mean(x * x) + 1e-5)


def rope(v, cos, sin, hs):
    v = v.reshape(-1, hs // 2, 2)
    a, b = v[..., 0], v[..., 1]
    return np.stack([a * cos - b * sin, a * sin + b * cos], -1).reshape(-1)


def silu(x):
    return x / (1.0 + np.exp(-x))


class Stats:
    def __init__(self):
        self.max = {}

    def record(self, name, layer, value):
        key = (name, layer)
        self.max[key] = max(self.max.get(key, 0.0), float(np.max(np.abs(value))))

    def save(self, path):
        keys = sorted(self.max, key=str)
        np.savez(path, names=np.array([k[0] for k in keys]),
                 layers=np.array([-1 if k[1] is None else k[1] for k in keys]),
                 values=np.array([self.max[k] for k in keys]))

    def load(self, path):
        data = np.load(path)
        for n, l, v in zip(data["names"], data["layers"], data["values"]):
            self.max[(str(n), None if l < 0 else int(l))] = float(v)

    def scale(self, name, layer, qmax):
        return max(self.max[(name, layer)], 1e-8) / qmax


# ---------------------------------------------------------------------------
# Integer encoding

def multiplier(real):
    """Encode a positive real as (m, s) with out = (x * m + 2^(s-1)) >> s."""
    if real <= 0 or real < 2.0 ** -32:
        return (0, 1)
    s = 30 - math.floor(math.log2(real))
    m = int(round(real * 2.0 ** s))
    if m >= 1 << 31:
        m //= 2
        s -= 1
    if s < 1:
        raise ValueError(f"multiplier {real} too large")
    if s > 62:
        return (0, 1)
    return (m, s)


def quantize_rows(w):
    scale = np.maximum(np.abs(w).max(axis=1), 1e-12) / 127.0
    q = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale


class Writer:
    """Little-endian blob builder; arrays start on ALIGN-byte boundaries."""

    def __init__(self):
        self.parts = []
        self.size = 0

    def raw(self, data):
        self.parts.append(data)
        self.size += len(data)

    def align(self):
        self.raw(b"\0" * (-self.size % ALIGN))

    def i32(self, *values):
        self.raw(struct.pack(f"<{len(values)}i", *values))

    def array(self, values, dtype):
        self.align()
        self.raw(np.ascontiguousarray(values, dtype=dtype).tobytes())

    def rq(self, pairs):
        self.array(np.array(pairs, dtype=np.int64).reshape(-1, 2), "<i4")

    def bytes(self):
        self.align()
        return b"".join(self.parts)


def quantize_int4(w, gshift):
    """Per-row scale times a uint8 scale per group of 2^gshift weights.

    Returns (q in [-8, 7], group scales in [1, 255], row scale). Each group
    picks the clipping ratio with the smallest squared error.
    """
    d, n = w.shape
    g = 1 << gshift
    wg = w.reshape(d, n // g, g)
    amax = np.abs(wg).max(axis=2)
    row = np.maximum(amax.max(axis=1), 1e-12) / 7.0 / 255.0
    best_q = best_sc = best_err = None
    for clip in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75):
        sc = np.clip(np.round(clip * amax / 7.0 / row[:, None]), 1, 255)
        step = (row[:, None] * sc)[..., None]
        q = np.clip(np.round(wg / step), -8, 7)
        err = ((wg - q * step) ** 2).sum(axis=2)
        if best_err is None:
            best_q, best_sc, best_err = q, sc, err
        else:
            better = err < best_err
            best_q = np.where(better[..., None], q, best_q)
            best_sc = np.where(better, sc, best_sc)
            best_err = np.minimum(err, best_err)
    return best_q.reshape(d, n).astype(np.int8), best_sc.astype(np.uint8), row


def matrix_records(weight, s_in, s_out, bits, gshift):
    """Encode weight[d][n] as NPU row records; returns (descriptor, bytes)."""
    d, n = weight.shape
    cols = -(-n // COL_ALIGN) * COL_ALIGN
    wpad = np.zeros((d, cols), dtype=weight.dtype)
    wpad[:, :n] = weight
    if bits == 8:
        q, row = quantize_rows(wpad)
        body = q.view(np.uint8)
        scales = np.zeros((d, 0), dtype=np.uint8)
    elif bits == 4:
        q, scales, row = quantize_int4(wpad, gshift)
        nib = (q.astype(np.uint8) & 15).reshape(d, cols // 2, 2)
        body = nib[..., 0] | (nib[..., 1] << 4)
        scales = np.pad(scales, ((0, 0), (0, -scales.shape[1] % 16)))
    else:
        raise ValueError(f"unsupported weight bits {bits}")
    header = np.zeros((d, 4), dtype="<i4")
    header[:, :2] = [multiplier(s_in * s / s_out) for s in row]
    rec = np.concatenate([header.view(np.uint8), scales, body], axis=1)
    return (d, cols, bits, gshift if bits == 4 else 0, rec.shape[1]), rec


def export(model, st, wbits=8, cls_bits=8, gshift=5):
    D, H, hs = model.dim, model.hidden, model.head_size
    s_res = st.scale("res", None, 32767)
    w = Writer()
    w.raw(MAGIC)
    w.i32(VERSION, D, H, model.layers, model.heads, model.kv_heads, model.vocab, model.seq)

    # Shared tables.
    eps = int(round(1e-5 / s_res ** 2 * 2 ** NORM_BITS))
    w.i32(NORM_BITS, PROB_BITS, eps, EXP_SIZE)
    exp_lut = np.round(np.exp(-np.arange(EXP_SIZE) / EXP_STEPS) * (1 << PROB_BITS))
    w.array(exp_lut, "<i4")
    ang = np.arange(model.seq)[:, None] / np.power(10000.0, np.arange(0, hs, 2) / hs)[None, :]
    # One row per position: cos then sin, padded to 16 bytes.
    rope = np.concatenate([np.cos(ang), np.sin(ang)], axis=1) * (1 << ROPE_BITS)
    rope = np.pad(np.round(rope), ((0, 0), (0, -rope.shape[1] % 8)))
    w.array(rope, "<i2")

    # The embedding keeps its own int8 table even when the checkpoint shares it
    # with the classifier: a token reads only one row of it.
    emb_q, emb_scale = quantize_rows(model.emb)
    w.array(emb_q, "<i1")
    w.rq([multiplier(s / s_res) for s in emb_scale])

    def rms(gain, s_out):
        # The multiplier carries the gain's sign.
        pairs = [multiplier(abs(g) / s_out / 2 ** NORM_BITS) for g in gain]
        w.rq([(int(np.sign(g)) * m, s) for g, (m, s) in zip(gain, pairs)])

    def linear(weight, s_in, s_out, bits=wbits):
        desc, rec = matrix_records(weight, s_in, s_out, bits, gshift)
        w.i32(*desc)
        w.array(rec, "<u1")

    for l in range(model.layers):
        s_xa = st.scale("xb_att", l, 127)
        s_q16, s_k16 = st.scale("q16", l, 32767), st.scale("k16", l, 32767)
        s_q8, s_k8, s_v8 = st.scale("q8", l, 127), st.scale("k8", l, 127), st.scale("v8", l, 127)
        # RoPE may grow one element by up to sqrt(2); keep q16/k16 wide enough for both.
        s_q16 = max(s_q16, st.scale("q8", l, 32767))
        s_k16 = max(s_k16, st.scale("k8", l, 32767))
        s_ao = st.scale("ao", l, 127)
        s_xf = st.scale("xb_ffn", l, 127)
        s_h1, s_h3 = st.scale("h1", l, 127), st.scale("h3", l, 127)
        s_hp = st.scale("hp", l, 127)

        rms(model.rms_att[l], s_xa)
        linear(model.wq[l], s_xa, s_q16)
        linear(model.wk[l], s_xa, s_k16)
        linear(model.wv[l], s_xa, s_v8)
        w.rq([multiplier(s_q16 / s_q8 / 2 ** ROPE_BITS),
              multiplier(s_k16 / s_k8 / 2 ** ROPE_BITS),
              multiplier(s_q8 * s_k8 / math.sqrt(hs) * EXP_STEPS),
              multiplier(s_v8 / 2 ** PROB_BITS / s_ao)])
        linear(model.wo[l], s_ao, s_res)
        rms(model.rms_ffn[l], s_xf)
        linear(model.w1[l], s_xf, s_h1)
        linear(model.w3[l], s_xf, s_h3)
        silu_lut = silu(np.arange(-128, 128) * s_h1)
        s_silu = np.abs(silu_lut).max() / 32767
        w.array(np.round(silu_lut / s_silu), "<i2")
        w.rq([multiplier(s_silu * s_h3 / s_hp)])
        linear(model.w2[l], s_hp, s_res)

    s_fin = st.scale("xfin", None, 127)
    s_logit = st.scale("logits", None, 1 << 24)
    rms(model.rms_final, s_fin)
    linear(model.wcls, s_fin, s_logit, cls_bits)
    w.align()
    w.i32(0x454E4421)  # "!DNE" end marker
    return w.bytes()


def image(payload, name):
    """Prefix the model with the descriptor the firmware and uploader check."""
    checksum = int(np.frombuffer(payload, dtype="<u4").sum(dtype=np.uint64) & 0xFFFFFFFF)
    header = IMAGE_MAGIC + struct.pack("<3I", IMAGE_VERSION, len(payload), checksum)
    return header + name.encode()[:15].ljust(16, b"\0") + payload


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", default="260K", choices=["260K", "15M", "42M", "110M"],
                    help="TinyStories checkpoint to quantize (default: %(default)s)")
    ap.add_argument("--model", type=Path, help="FP32 llama2.c checkpoint (default: from --size)")
    ap.add_argument("--tokenizer", type=Path, help="SentencePiece model (default: from --size)")
    ap.add_argument("--out", type=Path, help="output image (default: assets/llama2/stories<size>.lmdl)")
    ap.add_argument("--ref", type=Path, help="FP32 reference tokens (default: next to --out)")
    ap.add_argument("--stats", type=Path,
                    help="calibration cache (default: next to --out); reused when present")
    ap.add_argument("--wbits", type=int, default=8, choices=[4, 8],
                    help="weight bits of the layer matrices (default: %(default)s)")
    ap.add_argument("--cls-bits", type=int, choices=[4, 8],
                    help="weight bits of the classifier (default: --wbits)")
    ap.add_argument("--group", type=int, default=32, choices=[32, 64, 128],
                    help="int4 weights per group scale (default: %(default)s)")
    args = ap.parse_args()
    args.cls_bits = args.cls_bits or args.wbits

    name = f"stories{args.size}"
    if args.model is None:
        args.model = MODEL_DIR / (f"{name}/{name}.bin" if args.size == "260K" else f"{name}.bin")
    if args.tokenizer is None:
        args.tokenizer = ASSETS / ("tok512.model" if args.size == "260K" else "tokenizer.model")
    suffix = "" if args.wbits == args.cls_bits == 8 else f"-w{args.wbits}c{args.cls_bits}"
    args.out = args.out or ASSETS / f"{name}{suffix}.lmdl"
    args.ref = args.ref or args.out.with_name(f"{name}-fp32-ref.txt")
    args.stats = args.stats or args.out.with_name(f"{name}-stats.npz")

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    encode = lambda text: [1] + (sp.encode(text) if text else [])

    model = Model(args.model)
    steps = min(CALIBRATION_STEPS, model.seq)
    st = Stats()
    if args.stats.exists():
        st.load(args.stats)
        print(f"reusing calibration from {args.stats}")
    else:
        rng = np.random.default_rng(0)
        for i, prompt in enumerate(CALIBRATION_PROMPTS):
            toks = model.run(encode(prompt), steps, rng, 1.0, st)
            print(f"calibrate {i + 1:2d}/{len(CALIBRATION_PROMPTS)}: {len(toks)} tokens", flush=True)
        st.save(args.stats)
        print(f"wrote {args.stats}")

    gshift = args.group.bit_length() - 1
    blob = image(export(model, st, args.wbits, args.cls_bits, gshift), name + suffix)
    args.out.write_bytes(blob)
    print(f"wrote {args.out} ({len(blob)} bytes)")

    if args.ref.exists():
        print(f"keeping {args.ref}")
        return
    lines = []
    for prompt in TEST_PROMPTS:
        ids = encode(prompt)
        toks = model.run(ids, min(len(ids) - 1 + TEST_STEPS, model.seq))
        lines.append(f"{len(ids)} " + " ".join(map(str, toks)))
        print(f"fp32: {sp.decode(toks[1:])!r}")
    args.ref.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.ref}")


if __name__ == "__main__":
    main()
