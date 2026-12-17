"""Step 1: how well does a small open model handle each language?

Usage:  python src/eval_bpc.py
        python src/eval_bpc.py --adapter results/lora-jav   (after fine-tuning)
Writes results/eval*.json.
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import LANGS, bits_per_char, load_nusax

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")  # Apache-2.0, about 1 GB
p.add_argument("--adapter", default=None, help="folder of a LoRA adapter to load")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(args.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(device)
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter).to(device)

results = {"model": args.model, "adapter": args.adapter, "bits_per_char": {}}
for code in LANGS:
    texts = load_nusax(code, "test")  # 400 parallel sentences per language
    bpc = bits_per_char(model, tok, texts)
    results["bits_per_char"][code] = round(bpc, 4)
    print(f"{code}: {bpc:.3f} bits per character on {len(texts)} test sentences")

os.makedirs("results", exist_ok=True)
out = "results/eval_" + ("finetuned" if args.adapter else "base") + ".json"
with open(out, "w") as f:
    json.dump(results, f, indent=2)
print("saved", out)
