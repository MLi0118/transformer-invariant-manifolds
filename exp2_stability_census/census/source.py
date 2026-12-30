"""Find, download and open checkpoints; load text."""
import os
import re
import tempfile
from contextlib import contextmanager


def available_steps(path):
    """{step: revision or folder}. A local path may hold checkpoint-<step> subfolders."""
    if os.path.isdir(path):
        names = os.listdir(path)
    else:
        from huggingface_hub import list_repo_refs
        names = [b.name for b in list_repo_refs(path).branches]
    return {int(m.group(1)): n for n in names if (m := re.fullmatch(r"checkpoint-(\d+)", n))}


def networks(cfg, names=None):
    """One entry per network. Requested steps are mapped to the nearest saved one."""
    out = []
    for run in cfg["runs"]:
        if names and run["name"] not in names:
            continue
        base = {"run": run["name"], "size": run["size"], "path": run["path"], "text": run.get("text", cfg["text"])}
        if not run.get("steps"):
            out.append(base | {"step": None, "revision": None})
            continue
        have = available_steps(run["path"])
        if not have:
            raise RuntimeError(f"{run['path']} has no checkpoint-<step> branches")
        for s in sorted({min(have, key=lambda h: (abs(h - s), h)) for s in run["steps"]}):
            out.append(base | {"step": s, "revision": have[s]})
    return out


@contextmanager
def opened(net, keep):
    """Yields the Hugging Face model. Only weights and config are downloaded, never optimizer state."""
    from transformers import AutoModelForCausalLM
    if os.path.isdir(net["path"]):
        yield AutoModelForCausalLM.from_pretrained(os.path.join(net["path"], net["revision"] or ""))
        return
    from huggingface_hub import list_repo_files, snapshot_download
    files = list_repo_files(net["path"], revision=net["revision"])
    weights = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
    get = dict(repo_id=net["path"], revision=net["revision"], allow_patterns=["config.json", weights])
    if keep:
        yield AutoModelForCausalLM.from_pretrained(snapshot_download(**get))
    else:
        with tempfile.TemporaryDirectory(prefix="census_") as d:
            yield AutoModelForCausalLM.from_pretrained(snapshot_download(local_dir=d, **get))


def windows(spec, tokenizer, length, count):
    """LongTensor [count, length] of non-overlapping windows spread over the text."""
    import torch
    if spec.get("file"):
        text = open(spec["file"], encoding="utf-8").read()
        docs = [text]
    else:
        from datasets import load_dataset
        rows = load_dataset(spec["dataset"], spec.get("config"), split=spec["split"])["text"]
        docs = [t for t in rows if t.strip() and not t.strip().startswith("=")]
    ids, need = [], 4 * length * count                      # enough text to spread the windows out
    for t in docs:
        ids += tokenizer(t)["input_ids"]
        if len(ids) >= need:
            break
    total = len(ids) // length
    if total < count:
        raise RuntimeError(f"text gives only {total} windows of {length} tokens, {count} are needed")
    pick = [i * total // count for i in range(count)]
    return torch.tensor([ids[i * length:(i + 1) * length] for i in pick])


if __name__ == "__main__":
    import argparse
    import yaml
    ap = argparse.ArgumentParser(description="Check that every checkpoint can be found, without downloading weights.")
    ap.add_argument("--config", default="config.yaml")
    cfg, bad = yaml.safe_load(open(ap.parse_args().config)), 0
    for run in cfg["runs"]:
        try:
            ns = networks(cfg, [run["name"]])
            print(f"ok    {run['name']:20s} {len(ns)} network(s)  steps {[n['step'] for n in ns]}")
        except Exception as e:
            bad += 1
            print(f"FAIL  {run['name']:20s} {type(e).__name__}: {str(e).splitlines()[0]}")
    raise SystemExit(1 if bad else 0)
