"""Read a model's answer."""
import re
from .leansrc import read_blocks


def answer_text(out):
    return out.rsplit("</think>", 1)[-1]


def proof_from(out, name):
    """Proof of `name` in the last code block that states it, or None. The
    model's copy of the statement is ignored: we compile our own."""
    for code in reversed(re.findall(r"```(?:lean4?|tactics)?[ \t]*\n(.*?)```", answer_text(out), re.S)):
        for b in reversed(read_blocks(code)):
            if b.stmt and b.name.split(".")[-1] == name.split(".")[-1]:
                return b.proof
        if re.match(r"\s*by\b", code):
            return " " + code.strip()
    return None


def verdict(out):
    v = re.findall(r"VERDICT\W+(PROVED|FALSE|STUCK)\b", answer_text(out).upper())
    return v[-1] if v else "NONE"
