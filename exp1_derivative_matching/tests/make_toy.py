"""Random tiny models with a tokenizer, saved in Hugging Face format. Lets everything run offline."""
import sys
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (GPT2Config, GPT2LMHeadModel, GPTNeoConfig, GPTNeoForCausalLM, PreTrainedTokenizerFast)


def make(folder, texts, d=16, layers=3, spread=0.35):
    words = sorted({w for t in texts for w, _ in pre_tokenizers.Whitespace().pre_tokenize_str(t)})
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(["<unk>"] + words)}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    fast, V = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>"), len(words) + 1
    ids = dict(vocab_size=V, bos_token_id=0, eos_token_id=0, initializer_range=spread)
    torch.manual_seed(0)
    neo = GPTNeoForCausalLM(GPTNeoConfig(hidden_size=d, num_layers=2 * (layers // 2) or 2, num_heads=4,
                                         attention_types=[[["global", "local"], layers // 2 or 1]], **ids))
    g2 = GPT2LMHeadModel(GPT2Config(n_embd=d, n_layer=layers, n_head=4, scale_attn_by_inverse_layer_idx=True, **ids))
    for name, m in (("neo", neo), ("gpt2", g2)):
        m.save_pretrained(f"{folder}/{name}"); fast.save_pretrained(f"{folder}/{name}")


if __name__ == "__main__":
    sys.path.insert(0, ".")
    from dermatch.prompts import load
    make(sys.argv[1], [t for v in load().values() for t in v])
