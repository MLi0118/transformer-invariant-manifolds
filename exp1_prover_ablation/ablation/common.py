import json
import os
import yaml


def load_config(path):
    return yaml.safe_load(open(path))


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass                    # half-written last line of an interrupted run
    return out


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)


def append_jsonl(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # start on a fresh line even if the previous run died in the middle of one
    broken = os.path.exists(path) and os.path.getsize(path) and open(path, "rb").read()[-1:] != b"\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(("\n" if broken else "") + json.dumps(row, ensure_ascii=False) + "\n")


def w(cfg, *parts):
    return os.path.join(cfg["work"], *parts)
