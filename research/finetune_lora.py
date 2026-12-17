"""Step 2: lightweight fine-tuning (LoRA) of the small model on one language.

Trains only small adapter weights (under 1% of the model), so it runs on a free
Colab T4 GPU in minutes. Usage: python src/finetune_lora.py --lang jav
Saves the adapter to results/lora-<lang>/.
"""
import argparse
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import load_nusax

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--lang", default="jav", choices=["jav", "sun"])
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--batch_size", type=int, default=8)
args = p.parse_args()

torch.manual_seed(0)
random.seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(args.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(device)

lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
model = get_peft_model(model, lora)
model.print_trainable_parameters()

# Train on the train and valid splits; the test split stays unseen for evaluation.
texts = load_nusax(args.lang, "train") + load_nusax(args.lang, "valid")
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

model.train()
for epoch in range(args.epochs):
    random.shuffle(texts)
    total = 0.0
    for i in range(0, len(texts), args.batch_size):
        batch = ["\n" + t + tok.eos_token for t in texts[i:i + args.batch_size]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=128).to(device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100  # ignore padding
        loss = model(**enc, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        total += loss.item()
    steps = (len(texts) + args.batch_size - 1) // args.batch_size
    print(f"epoch {epoch + 1}: mean loss {total / steps:.3f}")

out = f"results/lora-{args.lang}"
model.save_pretrained(out)
print("saved adapter to", out)
