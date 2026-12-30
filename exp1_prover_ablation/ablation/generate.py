"""Sample from a model with vLLM.

    python -m ablation.generate --model goedel-v2-8b --prompts in.jsonl --out out.jsonl --n 8

Input rows: {"id", "prompt"}. Output rows add {"outputs", "finish", "too_long"}.
Finished ids are skipped, so an interrupted run continues.
"""
import argparse
import time
from .common import append_jsonl, load_config, read_jsonl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml"); ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, required=True); ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    cfg = load_config(a.config)
    m = next(x for x in cfg["models"] + [cfg["helper"]] if x["name"] == a.model)
    done = {r["id"] for r in read_jsonl(a.out)}
    todo = [r for r in read_jsonl(a.prompts) if r["id"] not in done]
    print(f"{a.model}: {len(todo)} prompts x {a.n} samples ({len(done)} already done)", flush=True)
    if not todo:
        return
    from vllm import LLM, SamplingParams
    llm = LLM(model=m["path"], tensor_parallel_size=m.get("tensor_parallel", 1), max_model_len=cfg["max_model_len"],
              trust_remote_code=m.get("trust_remote_code", False), seed=cfg["seed"], enable_prefix_caching=True,
              gpu_memory_utilization=m.get("gpu_memory_utilization", 0.9))
    tok, room = llm.get_tokenizer(), cfg["max_model_len"] - cfg["max_tokens"]
    fit = []
    for r in todo:
        text = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) > room:         # recorded, not truncated: the analysis drops the theorem in every condition
            append_jsonl(a.out, {"id": r["id"], "outputs": [], "finish": [], "too_long": True})
        else:
            fit.append((r["id"], {"prompt_token_ids": ids}))
    if len(fit) < len(todo):
        print(f"  {len(todo) - len(fit)} prompts over {room} tokens were skipped", flush=True)
    sp = SamplingParams(n=a.n, temperature=cfg["temperature"], top_p=cfg["top_p"], max_tokens=cfg["max_tokens"])
    t0 = time.time()
    for i in range(0, len(fit), a.batch):
        part = fit[i:i + a.batch]
        for (rid, _), o in zip(part, llm.generate([p for _, p in part], sp)):
            append_jsonl(a.out, {"id": rid, "outputs": [c.text for c in o.outputs],
                                 "finish": [c.finish_reason for c in o.outputs], "too_long": False})
        n = i + len(part)
        print(f"  {n}/{len(fit)}  about {(time.time() - t0) / n * (len(fit) - n) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
