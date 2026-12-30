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
import json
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
VERSION_V5 = 5
ALIGN = 16
COL_ALIGN = 32
EXP_STEPS = 64  # LUT entries per unit of the softmax exponent
EXP_SIZE = 16 * EXP_STEPS
ROPE_BITS = 14
NORM_BITS = 16  # rmsnorm computes x / rms in Q16 before the per-channel requantize
PROB_BITS = 15  # softmax probabilities are Q15
HP_DYN_FRAC = 12  # LQI8 v5 dynamic FFN intermediate fractional bits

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
INSTRUCT_CALIBRATION_PROMPTS = [
    "What is artificial intelligence?",
    "Explain how a CPU works.",
    "Write a short poem about the ocean.",
    "What are three benefits of exercise?",
    "Explain the water cycle in simple terms.",
    "List four planets in our solar system.",
    "Why is the sky blue?",
    "Give me a simple recipe for scrambled eggs.",
    "What is the difference between RAM and storage?",
    "Write a haiku about winter.",
    "How do plants make food?",
    "Explain what an algorithm is.",
    "What causes seasons on Earth?",
    "Suggest three ways to stay focused while studying.",
]
INSTRUCT_TEST_PROMPTS = [
    "What is artificial intelligence?",
    "Explain how a CPU works.",
    "Write a short poem about the ocean.",
    "What are three benefits of exercise?",
    "Explain the water cycle in simple terms.",
]
ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{prompt}\n\n### Response:\n"
)
CHATML_TEMPLATE = (
    "<|im_start|>system\n"
    "You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"
    "<|im_start|>user\n{prompt}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
CALIBRATION_STEPS = 256
TEST_STEPS = 128


# ---------------------------------------------------------------------------
# Pure-NumPy safetensors reader (handles BF16, F16, F32, F64 without PyTorch)

def _decode_safetensors_tensor(raw, dtype_str, shape, target_dtype):
    if dtype_str == "BF16":
        arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    elif dtype_str == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif dtype_str == "F32":
        arr = np.frombuffer(raw, dtype="<f4")
    elif dtype_str == "F64":
        arr = np.frombuffer(raw, dtype="<f8")
    else:
        raise ValueError(f"unsupported safetensors dtype {dtype_str!r}")
    return arr.reshape(shape).astype(target_dtype, copy=True)


def _read_safetensors_index(hf_dir):
    hf_dir = Path(hf_dir)
    index_path = hf_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        shard_names = sorted(set(weight_map.values()))
        shard_paths = [hf_dir / s for s in shard_names]
    else:
        single = hf_dir / "model.safetensors"
        if single.exists():
            shard_paths = [single]
        else:
            shard_paths = sorted(hf_dir.glob("model-*.safetensors"))
            if not shard_paths:
                raise FileNotFoundError(f"no safetensors files found in {hf_dir}")

    tensor_index = {}
    for path in shard_paths:
        with open(path, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            begin, end = meta["data_offsets"]
            tensor_index[name] = (path, data_start + begin, end - begin, meta["dtype"], tuple(meta["shape"]))
    return tensor_index


def permute_rope_hf_to_interleaved(w, n_heads, hs):
    """Permute HF half-split RoPE rows [0..hs/2-1, hs/2..hs-1] to interleaved [0,1, 2,3, ...]."""
    return w.reshape(n_heads, 2, hs // 2, -1).transpose(0, 2, 1, 3).reshape(n_heads * hs, -1)


def detect_alt_eos(hf_dir, bos_id, eos_id):
    tok_cfg_path = Path(hf_dir) / "tokenizer_config.json"
    if not tok_cfg_path.exists():
        return -1
    tok_cfg = json.loads(tok_cfg_path.read_text())
    added = tok_cfg.get("added_tokens_decoder", {})
    for tid_str, meta in added.items():
        if meta.get("content") == "<|endoftext|>":
            tid = int(tid_str)
            if tid != bos_id and tid != eos_id:
                return tid
    return -1


def detect_prompt_style(hf_dir):
    tok_cfg_path = Path(hf_dir) / "tokenizer_config.json"
    if tok_cfg_path.exists():
        tok_cfg = json.loads(tok_cfg_path.read_text())
        if "<|im_start|>" in str(tok_cfg.get("chat_template", "")):
            return "chatml"
    return "alpaca"


def format_prompt(prompt, style):
    if style == "alpaca":
        return ALPACA_TEMPLATE.format(prompt=prompt)
    if style == "chatml":
        return CHATML_TEMPLATE.format(prompt=prompt)
    return prompt


def load_hf_tokenizer(path):
    from tokenizers import Tokenizer
    raw = Tokenizer.from_file(str(path))
    return raw.compile() if hasattr(raw, "compile") else raw


# ---------------------------------------------------------------------------
# FP32 model (mirrors llama2.c run.c and supports HF LlamaForCausalLM)

class Model:
    def __init__(self, path=None):
        self.eps = 1e-5
        self.rope_theta = 10000.0
        self.bos_id = 1
        self.eos_id = 2
        self.alt_eos_id = -1
        self.stop_tokens = {1, 2}
        if path is None:
            return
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

    @classmethod
    def from_hf(cls, hf_dir, max_seq=1024, alt_eos=None):
        hf_dir = Path(hf_dir)
        cfg = json.loads((hf_dir / "config.json").read_text())
        m = cls(None)
        m.dim = int(cfg["hidden_size"])
        m.hidden = int(cfg["intermediate_size"])
        m.layers = int(cfg["num_hidden_layers"])
        m.heads = int(cfg["num_attention_heads"])
        m.kv_heads = int(cfg.get("num_key_value_heads", m.heads))
        m.head_size = int(cfg.get("head_dim", m.dim // m.heads))
        m.kv_dim = m.head_size * m.kv_heads
        m.vocab = int(cfg["vocab_size"])
        m.seq = min(int(cfg.get("max_position_embeddings", max_seq)), max_seq)
        m.eps = float(cfg.get("rms_norm_eps", 1e-5))
        rope_params = cfg.get("rope_parameters") or {}
        m.rope_theta = float(cfg.get("rope_theta") or rope_params.get("rope_theta", 10000.0))
        m.shared = bool(cfg.get("tie_word_embeddings", True))
        raw_bos = cfg.get("bos_token_id", 1)
        m.bos_id = -1 if raw_bos is None else int(raw_bos)
        raw_eos = cfg.get("eos_token_id", 2)
        extra_eos = -1
        if isinstance(raw_eos, list):
            m.eos_id = int(raw_eos[0])
            if len(raw_eos) > 1:
                extra_eos = int(raw_eos[1])
        else:
            m.eos_id = int(raw_eos)
        if alt_eos is not None:
            m.alt_eos_id = int(alt_eos)
        elif extra_eos >= 0 and extra_eos != m.eos_id:
            m.alt_eos_id = extra_eos
        else:
            m.alt_eos_id = detect_alt_eos(hf_dir, m.bos_id, m.eos_id)
        m.stop_tokens = {t for t in (m.bos_id, m.eos_id, m.alt_eos_id) if t >= 0}
        rope_interleaved = bool(cfg.get("rope_interleaved", False))

        if m.dim != m.heads * m.head_size:
            raise ValueError(f"unsupported head_dim {m.head_size} for dim {m.dim}, heads {m.heads}")

        index = _read_safetensors_index(hf_dir)
        dtype = np.float32
        handles = {}

        def load(name):
            if name not in index:
                raise KeyError(f"missing tensor {name!r} in {hf_dir}")
            path, offset, nbytes, dtype_str, shape = index[name]
            if path not in handles:
                handles[path] = open(path, "rb")
            f = handles[path]
            f.seek(offset)
            raw = f.read(nbytes)
            if len(raw) != nbytes:
                raise IOError(f"short read for tensor {name!r} in {path}")
            return _decode_safetensors_tensor(raw, dtype_str, shape, dtype)

        try:
            L, D, H, KV = m.layers, m.dim, m.hidden, m.kv_dim
            m.emb = load("model.embed_tokens.weight")
            m.rms_att = np.empty((L, D), dtype=dtype)
            m.wq = np.empty((L, D, D), dtype=dtype)
            m.wk = np.empty((L, KV, D), dtype=dtype)
            m.wv = np.empty((L, KV, D), dtype=dtype)
            m.wo = np.empty((L, D, D), dtype=dtype)
            m.rms_ffn = np.empty((L, D), dtype=dtype)
            m.w1 = np.empty((L, H, D), dtype=dtype)
            m.w2 = np.empty((L, D, H), dtype=dtype)
            m.w3 = np.empty((L, H, D), dtype=dtype)
            for l in range(L):
                pfx = f"model.layers.{l}"
                m.rms_att[l] = load(f"{pfx}.input_layernorm.weight")
                wq = load(f"{pfx}.self_attn.q_proj.weight")
                wk = load(f"{pfx}.self_attn.k_proj.weight")
                if not rope_interleaved:
                    wq = permute_rope_hf_to_interleaved(wq, m.heads, m.head_size)
                    wk = permute_rope_hf_to_interleaved(wk, m.kv_heads, m.head_size)
                m.wq[l] = wq
                m.wk[l] = wk
                m.wv[l] = load(f"{pfx}.self_attn.v_proj.weight")
                m.wo[l] = load(f"{pfx}.self_attn.o_proj.weight")
                m.rms_ffn[l] = load(f"{pfx}.post_attention_layernorm.weight")
                m.w1[l] = load(f"{pfx}.mlp.gate_proj.weight")
                m.w2[l] = load(f"{pfx}.mlp.down_proj.weight")
                m.w3[l] = load(f"{pfx}.mlp.up_proj.weight")
            m.rms_final = load("model.norm.weight")
            if m.shared or "lm_head.weight" not in index:
                m.wcls = m.emb
            else:
                m.wcls = load("lm_head.weight")
        finally:
            for f in handles.values():
                f.close()
        return m

    def run(self, tokens, steps, rng=None, temperature=0.0, stats=None, return_logits=False):
        """Feed `tokens`, then generate until `steps` positions; return all tokens."""
        D, hs, KV = self.dim, self.head_size, self.kv_dim
        kv_mul = self.heads // self.kv_heads
        kc = np.zeros((self.layers, self.seq, KV), dtype=self.emb.dtype)
        vc = np.zeros((self.layers, self.seq, KV), dtype=self.emb.dtype)
        freqs = 1.0 / np.power(self.rope_theta, np.arange(0, hs, 2) / hs)
        out = list(tokens)
        token = out[0]
        rec = stats.record if stats else (lambda *a: None)
        last_logits = None

        for pos in range(steps):
            x = self.emb[token].copy()
            rec("res", None, x)
            ang = pos * freqs
            cos, sin = np.cos(ang), np.sin(ang)
            for l in range(self.layers):
                xb = rmsnorm(x, self.rms_att[l], self.eps)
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
                ao = np.zeros(D, dtype=x.dtype)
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
                xb = rmsnorm(x, self.rms_ffn[l], self.eps)
                rec("xb_ffn", l, xb)
                h1 = self.w1[l] @ xb
                h3 = self.w3[l] @ xb
                rec("h1", l, h1)
                rec("h3", l, h3)
                hp = silu(h1) * h3
                rec("hp", l, hp)
                x = x + self.w2[l] @ hp
                rec("res", None, x)
            xf = rmsnorm(x, self.rms_final, self.eps)
            rec("xfin", None, xf)
            logits = self.wcls @ xf
            rec("logits", None, logits)
            last_logits = logits

            if pos + 1 < len(out):
                token = out[pos + 1]
                continue
            if temperature > 0:
                p = np.exp((logits - logits.max()) / temperature)
                token = int(rng.choice(len(p), p=p / p.sum()))
            else:
                token = int(np.argmax(logits))
            if token in self.stop_tokens:
                break
            out.append(token)
        if return_logits:
            return out, last_logits
        return out


def rmsnorm(x, w, eps=1e-5):
    return w * x / np.sqrt(np.mean(x * x) + eps)


def rope(v, cos, sin, hs):
    v = v.reshape(-1, hs // 2, 2)
    a, b = v[..., 0], v[..., 1]
    return np.stack([a * cos - b * sin, a * sin + b * cos], -1).reshape(-1)


def silu(x):
    return x / (1.0 + np.exp(-x))


class Stats:
    def __init__(self):
        self.max = {}
        self.chan_max = {}

    def record(self, name, layer, value):
        key = (name, layer)
        abs_val = np.abs(value)
        self.max[key] = max(self.max.get(key, 0.0), float(np.max(abs_val)))
        if name in ("xb_att", "xb_ffn"):
            if key in self.chan_max:
                self.chan_max[key] = np.maximum(self.chan_max[key], abs_val)
            else:
                self.chan_max[key] = np.array(abs_val, dtype=np.float64, copy=True)

    def save(self, path):
        keys = sorted(self.max, key=str)
        payload = {
            "names": np.array([k[0] for k in keys]),
            "layers": np.array([-1 if k[1] is None else k[1] for k in keys]),
            "values": np.array([self.max[k] for k in keys]),
        }
        if self.chan_max:
            ckeys = sorted(self.chan_max, key=str)
            payload["chan_names"] = np.array([k[0] for k in ckeys])
            payload["chan_layers"] = np.array([-1 if k[1] is None else k[1] for k in ckeys])
            for i, k in enumerate(ckeys):
                payload[f"chan_{i}"] = self.chan_max[k]
        np.savez(path, **payload)

    def load(self, path):
        data = np.load(path)
        for n, l, v in zip(data["names"], data["layers"], data["values"]):
            self.max[(str(n), None if l < 0 else int(l))] = float(v)
        if "chan_names" in data:
            for i, (n, l) in enumerate(zip(data["chan_names"], data["chan_layers"])):
                self.chan_max[(str(n), None if l < 0 else int(l))] = data[f"chan_{i}"].astype(np.float64)

    def scale(self, name, layer, qmax):
        return max(self.max[(name, layer)], 1e-8) / qmax


def apply_smoothquant(model, st, alpha):
    """Offline SmoothQuant: fold per-channel RMSNorm activation scales into weights."""
    D = model.dim
    floor = np.full(D, 1e-6, dtype=np.float64)
    for l in range(model.layers):
        if ("xb_att", l) not in st.chan_max or ("xb_ffn", l) not in st.chan_max:
            raise ValueError(
                f"SmoothQuant requires per-channel stats for layer {l}; "
                "delete the cached *-stats.npz and recalibrate."
            )
        # Attention input smoothing
        act_max = np.maximum(st.chan_max[("xb_att", l)], 1e-6)
        w_max = np.maximum.reduce([
            np.abs(model.wq[l]).max(axis=0).astype(np.float64),
            np.abs(model.wk[l]).max(axis=0).astype(np.float64),
            np.abs(model.wv[l]).max(axis=0).astype(np.float64),
            floor,
        ])
        s = np.clip((act_max ** alpha) / (w_max ** (1.0 - alpha)), 1e-3, 1e3)
        s_w = s.astype(model.rms_att.dtype)
        model.rms_att[l] /= s_w
        model.wq[l] *= s_w[None, :]
        model.wk[l] *= s_w[None, :]
        model.wv[l] *= s_w[None, :]
        st.chan_max[("xb_att", l)] = act_max / s
        st.max[("xb_att", l)] = float(np.max(act_max / s))

        # FFN input smoothing
        act_max = np.maximum(st.chan_max[("xb_ffn", l)], 1e-6)
        w_max = np.maximum.reduce([
            np.abs(model.w1[l]).max(axis=0).astype(np.float64),
            np.abs(model.w3[l]).max(axis=0).astype(np.float64),
            floor,
        ])
        s = np.clip((act_max ** alpha) / (w_max ** (1.0 - alpha)), 1e-3, 1e3)
        s_w = s.astype(model.rms_ffn.dtype)
        model.rms_ffn[l] /= s_w
        model.w1[l] *= s_w[None, :]
        model.w3[l] *= s_w[None, :]
        st.chan_max[("xb_ffn", l)] = act_max / s
        st.max[("xb_ffn", l)] = float(np.max(act_max / s))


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


def quantize_int6(w):
    """Per-row symmetric 6-bit quantization in [-31, 31], packed 4 per 3 bytes (LE)."""
    d, cols = w.shape
    scale = np.maximum(np.abs(w).max(axis=1), 1e-12) / 31.0
    q = np.clip(np.round(w / scale[:, None]), -31, 31).astype(np.int8)
    u6 = (q.astype(np.uint8) & 0x3F).astype(np.uint32).reshape(d, cols // 4, 4)
    packed = u6[..., 0] | (u6[..., 1] << 6) | (u6[..., 2] << 12) | (u6[..., 3] << 18)
    body = np.empty((d, (cols // 4) * 3), dtype=np.uint8)
    body[:, 0::3] = (packed & 0xFF).astype(np.uint8)
    body[:, 1::3] = ((packed >> 8) & 0xFF).astype(np.uint8)
    body[:, 2::3] = ((packed >> 16) & 0xFF).astype(np.uint8)
    pad = -body.shape[1] % 16
    if pad:
        body = np.pad(body, ((0, 0), (0, pad)))
    return body, scale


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
    elif bits == 6:
        body, row = quantize_int6(wpad)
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


def export(model, st, wbits=8, cls_bits=8, gshift=5, version=VERSION):
    D, H, hs = model.dim, model.hidden, model.head_size
    hdr = version == VERSION_V5
    if hdr:
        s_res = max(st.scale("res", None, 1 << 24), math.sqrt(model.eps * (1 << NORM_BITS) / (1 << 28)))
    else:
        s_res = st.scale("res", None, 32767)
    w = Writer()
    w.raw(MAGIC)
    if hdr:
        w.i32(version, D, H, model.layers, model.heads, model.kv_heads, model.vocab, model.seq,
              model.bos_id, model.eos_id, model.alt_eos_id)
    else:
        w.i32(version, D, H, model.layers, model.heads, model.kv_heads, model.vocab, model.seq)

    # Shared tables.
    eps = int(round(model.eps / (s_res ** 2) * (1 << NORM_BITS)))
    w.i32(NORM_BITS, PROB_BITS, eps, EXP_SIZE)
    exp_lut = np.round(np.exp(-np.arange(EXP_SIZE) / EXP_STEPS) * (1 << PROB_BITS))
    w.array(exp_lut, "<i4")
    ang = np.arange(model.seq)[:, None] / np.power(model.rope_theta, np.arange(0, hs, 2) / hs)[None, :]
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
        s_h1 = st.scale("h1", l, 32767 if hdr else 127)
        s_h3 = st.scale("h3", l, 32767 if hdr else 127)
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
        if hdr:
            silu_lut = silu(np.linspace(-32768.0, 32768.0, 257) * s_h1)
            s_silu = max(float(np.abs(silu_lut).max()), 1e-12) / 32767.0
            w.array(np.round(silu_lut / s_silu), "<i2")
            w.rq([multiplier(s_silu * s_h3 / (s_hp / (1 << HP_DYN_FRAC)))])
        else:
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
    ap.add_argument("--hf-dir", type=Path,
                    help="HuggingFace LlamaForCausalLM directory (config.json, model.safetensors, tokenizer.json)")
    ap.add_argument("--name", help="model name for output files and LMDL header")
    ap.add_argument("--max-seq", type=int, default=1024,
                    help="maximum context length for --hf-dir models (default: %(default)s)")
    ap.add_argument("--alt-eos", type=int, help="override alt_eos_token_id in LQI8 v5 header")
    ap.add_argument("--smoothquant", type=float, default=0.0,
                    help="SmoothQuant migration strength alpha in [0, 1] (default: %(default)s)")
    ap.add_argument("--prompt-style", choices=["stories", "alpaca", "chatml"],
                    help="calibration/test prompt style (default: stories for .bin, auto for --hf-dir)")
    ap.add_argument("--calib-steps", type=int, default=CALIBRATION_STEPS,
                    help="max positions per calibration prompt (default: %(default)s)")
    ap.add_argument("--tokenizer", type=Path, help="tokenizer file (.model or .json)")
    ap.add_argument("--out", type=Path, help="output image (default: assets/llama2/<name>.lmdl)")
    ap.add_argument("--ref", type=Path, help="FP32 reference tokens (default: next to --out)")
    ap.add_argument("--stats", type=Path,
                    help="calibration cache (default: next to --out); reused when present")
    ap.add_argument("--wbits", type=int, default=8, choices=[4, 6, 8],
                    help="weight bits of the layer matrices (default: %(default)s)")
    ap.add_argument("--cls-bits", type=int, choices=[4, 6, 8],
                    help="weight bits of the classifier (default: --wbits)")
    ap.add_argument("--group", type=int, default=32, choices=[32, 64, 128],
                    help="int4 weights per group scale (default: %(default)s)")
    args = ap.parse_args()
    args.cls_bits = args.cls_bits or args.wbits

    is_hf = args.hf_dir is not None
    if is_hf:
        name = args.name or args.hf_dir.name
        if args.tokenizer is None:
            args.tokenizer = args.hf_dir / "tokenizer.json"
        style = args.prompt_style or detect_prompt_style(args.hf_dir)
        model = Model.from_hf(args.hf_dir, max_seq=args.max_seq, alt_eos=args.alt_eos)
        version = VERSION_V5
    else:
        name = args.name or f"stories{args.size}"
        if args.model is None:
            args.model = MODEL_DIR / (f"{name}/{name}.bin" if args.size == "260K" else f"{name}.bin")
        if args.tokenizer is None:
            args.tokenizer = ASSETS / ("tok512.model" if args.size == "260K" else "tokenizer.model")
        style = args.prompt_style or "stories"
        model = Model(args.model)
        version = VERSION

    suffix = "" if args.wbits == args.cls_bits == 8 else f"-w{args.wbits}c{args.cls_bits}"
    args.out = args.out or ASSETS / f"{name}{suffix}.lmdl"
    args.ref = args.ref or args.out.with_name(f"{name}-fp32-ref.txt")
    args.stats = args.stats or args.out.with_name(f"{name}-stats.npz")

    if str(args.tokenizer).endswith(".json"):
        tok = load_hf_tokenizer(args.tokenizer)

        def encode(text):
            formatted = format_prompt(text, style)
            ids = list(tok.encode(formatted, add_special_tokens=False).ids) if formatted else []
            if model.bos_id >= 0 and (not ids or ids[0] != model.bos_id):
                ids = [model.bos_id] + ids
            return ids

        def decode(ids):
            return tok.decode(ids, skip_special_tokens=True)
    else:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))

        def encode(text):
            formatted = format_prompt(text, style)
            return [model.bos_id] + (sp.encode(formatted) if formatted else [])

        def decode(ids):
            return sp.decode(ids[1:] if ids and ids[0] == model.bos_id else ids)

    calib_prompts = CALIBRATION_PROMPTS if style == "stories" else INSTRUCT_CALIBRATION_PROMPTS
    test_prompts = TEST_PROMPTS if style == "stories" else INSTRUCT_TEST_PROMPTS
    steps = min(args.calib_steps, model.seq)
    st = Stats()
    if args.stats.exists():
        st.load(args.stats)
        print(f"reusing calibration from {args.stats}")
    else:
        rng = np.random.default_rng(0)
        for i, prompt in enumerate(calib_prompts):
            toks = model.run(encode(prompt), steps, rng, 1.0, st)
            print(f"calibrate {i + 1:2d}/{len(calib_prompts)}: {len(toks)} tokens", flush=True)
        st.save(args.stats)
        print(f"wrote {args.stats}")

    if args.smoothquant > 0.0:
        print(f"applying SmoothQuant (alpha={args.smoothquant})")
        apply_smoothquant(model, st, args.smoothquant)

    gshift = args.group.bit_length() - 1
    blob = image(export(model, st, args.wbits, args.cls_bits, gshift, version=version), name + suffix)
    args.out.write_bytes(blob)
    print(f"wrote {args.out} ({len(blob)} bytes, LQI8 v{version})")

    if args.ref.exists():
        print(f"keeping {args.ref}")
        return
    lines = []
    for prompt in test_prompts:
        ids = encode(prompt)
        toks = model.run(ids, min(len(ids) - 1 + TEST_STEPS, model.seq))
        lines.append(f"{len(ids)} " + " ".join(map(str, toks)))
        print(f"fp32: {decode(toks)!r}")
    args.ref.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.ref}")


if __name__ == "__main__":
    main()
