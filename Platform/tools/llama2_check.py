#!/usr/bin/env python3
"""Run the integer Llama2 on the host with the CPU kernels and the fake NPU.

Checks that both backends produce bit-identical logits, then reports how often
the integer model's top-1 token agrees with the FP32 reference.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "llama2"


def run(binary, backend, model, ref):
    out = subprocess.run([str(binary), backend, str(model), str(ref)],
                         check=True, capture_output=True, text=True).stdout.splitlines()
    teacher, generated = [], []
    for line in out:
        kind, *rest = line.split()
        if kind == "teacher":
            teacher.append((int(rest[0]), int(rest[1]), rest[2]))
        elif kind == "generate":
            generated.append([int(t) for t in rest])
    return teacher, generated


def load_decoder(tokenizer_path):
    if str(tokenizer_path).endswith(".json"):
        from tokenizers import Tokenizer
        raw = Tokenizer.from_file(str(tokenizer_path))
        tok = raw.compile() if hasattr(raw, "compile") else raw
        return True, (lambda ids: tok.decode(ids, skip_special_tokens=True))
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    return False, (lambda ids: sp.decode(ids))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("binary", type=Path)
    ap.add_argument("--model", default=ASSETS / "stories260K-int8.bin", type=Path)
    ap.add_argument("--ref", default=ASSETS / "stories260K-fp32-ref.txt", type=Path)
    ap.add_argument("--tokenizer", default=ASSETS / "tok512.model", type=Path)
    ap.add_argument("--cpu-only", action="store_true", help="only run and report the CPU backend")
    args = ap.parse_args()

    cpu = run(args.binary, "cpu", args.model, args.ref)
    if args.cpu_only:
        print(f"CPU backend verified on {len(cpu[0])} prompts (GEMM == GEMV checked inside binary)")
    else:
        npu = run(args.binary, "npu", args.model, args.ref)
        if cpu != npu:
            print("FAIL: CPU and NPU backends differ")
            for i, (a, b) in enumerate(zip(cpu[0], npu[0])):
                print(f"  prompt {i}: cpu {a} npu {b}")
            return 1
        print(f"CPU and NPU backends are bit-identical on {len(cpu[0])} prompts")

    is_hf, decode = load_decoder(args.tokenizer)
    refs = [list(map(int, line.split())) for line in args.ref.read_text().splitlines()]
    matched = total = 0
    for (m, t, _), gen, ref in zip(cpu[0], cpu[1], refs):
        matched += m
        total += t
        prompt = ref[1:1 + ref[0]]
        print(f"\n[{m}/{t} = {100.0 * m / t:.1f}% top-1 match with FP32]")
        print(decode((prompt if is_hf else prompt[1:]) + gen))
    print(f"\nOverall top-1 agreement with FP32: {matched}/{total} = {100.0 * matched / total:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
