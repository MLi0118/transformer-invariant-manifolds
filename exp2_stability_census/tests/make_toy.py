"""Random tiny runs with fake training steps, a tokenizer and text. Lets everything run offline."""
import os
import random
import sys
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, GPTNeoConfig, GPTNeoForCausalLM, PreTrainedTokenizerFast

WORDS = "the a cat dog sat ran on under tree house and then it was big small red blue sun moon river stone bird fish".split()


def make(folder, runs=3, steps=(0, 100, 1000), d=16, layers=3):
    os.makedirs(folder, exist_ok=True)
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(["<unk>"] + WORDS)}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>").save_pretrained(f"{folder}/tokenizer")
    rng = random.Random(0)
    with open(f"{folder}/text.txt", "w") as f:
        f.write(" ".join(rng.choice(WORDS) for _ in range(40000)))
    ids = dict(vocab_size=len(WORDS) + 1, bos_token_id=0, eos_token_id=0)
    for r in range(runs):
        for j, s in enumerate(steps):                       # later "steps" get larger weights
            torch.manual_seed(r)
            m = GPT2LMHeadModel(GPT2Config(n_embd=d, n_layer=layers, n_head=4, initializer_range=0.1 + 0.12 * j,
                                           scale_attn_by_inverse_layer_idx=True, reorder_and_upcast_attn=True, **ids))
            m.save_pretrained(f"{folder}/run{r}/checkpoint-{s}")
    torch.manual_seed(9)
    GPTNeoForCausalLM(GPTNeoConfig(hidden_size=d, num_layers=2, num_heads=4, attention_types=[[["global", "local"], 1]],
                                   initializer_range=0.3, **ids)).save_pretrained(f"{folder}/neo")


if __name__ == "__main__":
    make(sys.argv[1])
