"""Shared helpers: load NusaX sentences and measure bits per character.

NusaX (https://github.com/IndoNLP/nusax) has the SAME sentences in Indonesian
and 10 regional languages, so we can compare languages fairly.
Data license: CC-BY-SA 4.0. Cite the NusaX paper (Winata et al., EACL 2023).
"""
import math

import pandas as pd
import torch
import torch.nn.functional as F

NUSAX_URL = ("https://raw.githubusercontent.com/IndoNLP/nusax/main/"
             "datasets/sentiment/{lang}/{split}.csv")

# Short code -> folder name used in the NusaX repo.
LANGS = {"ind": "indonesian", "jav": "javanese", "sun": "sundanese"}


def load_nusax(lang: str, split: str) -> list[str]:
    """Return the sentences for one language and split (train, valid, test)."""
    url = NUSAX_URL.format(lang=LANGS[lang], split=split)
    return pd.read_csv(url)["text"].astype(str).tolist()


@torch.no_grad()
def bits_per_char(model, tok, texts, batch_size=16) -> float:
    """Average bits the model needs per character of text. Lower is better.

    We divide by characters, not tokens, because the tokenizer splits
    regional languages into more pieces, and per-token scores would hide that.
    """
    model.eval()
    device = next(model.parameters()).device
    tok.padding_side = "right"
    total_nll, total_chars = 0.0, 0
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        # A leading newline means the model must predict every character of the text.
        enc = tok(["\n" + t for t in batch], return_tensors="pt", padding=True).to(device)
        logits = model(**enc).logits[:, :-1].float()
        labels = enc["input_ids"][:, 1:]
        mask = enc["attention_mask"][:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                              reduction="none").view(labels.shape)
        total_nll += (nll * mask).sum().item()
        total_chars += sum(len(t) for t in batch)
    return total_nll / total_chars / math.log(2)
