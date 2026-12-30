"""A small source-level reader for Lean 4 files.

It splits a file into top-level blocks (a command at column 0 plus its doc
comment, attributes and `... in` prefixes) and splits a theorem into statement
and proof. It is not a full parser. Anything it misreads is caught later:
`check gold` puts each original proof back through the same path, and tasks
whose original proof does not compile are dropped.
"""
import os
import re
from dataclasses import dataclass, field

CMD = ("theorem lemma def structure abbrev instance class inductive example variable open section namespace end "
       "set_option attribute omit include local notation scoped universe import macro macro_rules syntax elab "
       "axiom opaque export deriving infixl infixr infix prefix postfix initialize run_cmd mutual").split()
MODS = "private protected noncomputable partial unsafe nonrec public meta".split()
DECL = "theorem lemma def structure abbrev instance class inductive axiom opaque".split()
START = re.compile(r"(?:@\[|(?:%s)\b|#\w+)" % "|".join(CMD + MODS))
IDENT = r"[^\W\d](?:[\w'!?₀-₉]|\.(?=[^\W\d]))*"
OPEN, CLOSE = "([{⟨⟦⦃⌊⌈", ")]}⟩⟧⦄⌋⌉"


def mask(src):
    """Same-length text with comments and strings blanked (newlines kept)."""
    out, i, n = list(src), 0, len(src)

    def blank(a, b):
        for j in range(a, b):
            if out[j] != "\n":
                out[j] = " "

    while i < n:
        if src.startswith("--", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            blank(i, j); i = j
        elif src.startswith("/-", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/-", j):
                    depth += 1; j += 2
                elif src.startswith("-/", j):
                    depth -= 1; j += 2
                else:
                    j += 1
            blank(i, j); i = j
        elif src[i] == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            blank(i + 1, min(j, n)); i = min(j, n) + 1
        else:
            i += 1
    return "".join(out)


@dataclass
class Block:
    text: str
    line: int                      # 1-based first line
    kind: str = ""                 # theorem, def, open, ... ("" = comment or blank)
    name: str = ""                 # as written
    full: str = ""                 # with namespaces
    private: bool = False
    in_prefix: str = ""            # `omit ... in` / `set_option ... in` lines
    stmt: str = ""                 # "theorem foo ... : goal", modifiers removed
    proof: str = ""                # text after `:=`
    file: str = ""
    scope: list = field(default_factory=list)      # open/variable/... in force before the block


def split_statement(text):
    """Offset of the `:=` that starts the proof, or -1. A `:=` belonging to a
    `let`/`have` inside the statement is skipped."""
    m, depth, pending = mask(text), 0, 0
    for t in re.finditer(r":=|[%s%s]|\b(?:let|have|letI|haveI)\b|\n\s*\|" % (re.escape(OPEN), re.escape(CLOSE)), m):
        s = t.group()
        if s in OPEN:
            depth += 1
        elif s in CLOSE:
            depth -= 1
        elif depth == 0 and s == ":=":
            if pending:
                pending -= 1
            else:
                return t.start()
        elif depth == 0 and s.lstrip().startswith("|"):
            if s.strip() == "|" and not re.search(r"\|[^|\n]*\|", m[t.start():].split("\n")[1]):
                return -1                                   # equation-compiler style proof
        elif depth == 0 and s != ":=":
            pending += 1
    return -1


def _parse(b):
    m, pos = mask(b.text), 0
    while True:                                             # peel `X ... in` prefixes
        t = re.compile(r"\s*(?:omit|set_option|open|include|attribute|variable)\b[^\n]*?\bin\b(?=\s)").match(m, pos)
        if not t:
            break
        b.in_prefix += b.text[pos:t.end()].strip() + "\n"; pos = t.end()
    body = m[pos:]
    t = re.match(r"\s*(?:@\[[^\]]*\]\s*)*((?:(?:%s)\s+)*)(%s)\b" % ("|".join(MODS), "|".join(CMD)), body)
    if not t:
        return
    b.kind, b.private = t.group(2), "private" in t.group(1)
    if b.kind in DECL:
        nm = re.match(r"\s*(%s)" % IDENT, body[t.end():])
        b.name = nm.group(1) if nm else ""
    if b.kind in ("theorem", "lemma"):
        s = b.text[pos + t.start(2):]
        k = split_statement(s)
        if k >= 0:
            b.stmt, b.proof = s[:k].rstrip(), s[k + 2:].rstrip()


def read_blocks(src, file=""):
    lines, m = src.split("\n"), mask(src).split("\n")
    raw_starts, prev_open = [0], False
    in_doc = None
    for i, (raw, ms) in enumerate(zip(lines, m)):
        if raw.startswith("/-") and in_doc is None:         # a comment at column 0 opens a block
            in_doc = i; raw_starts.append(i)
        elif START.match(ms):
            if in_doc is None and not prev_open:
                raw_starts.append(i)
            in_doc = None
            # a prefix ending in `in`, or attributes alone, continue into the next command
            prev_open = bool(re.search(r"\bin\s*$", ms) or re.match(r"@\[[^\]]*\]\s*$", ms))
        elif raw and not raw[0].isspace() and ms.strip():
            in_doc = None
        if raw.startswith("/-!") or raw.startswith("/-\n") or raw.rstrip() == "/-":
            in_doc = None if not prev_open else in_doc
        if in_doc == i and prev_open:
            raw_starts.pop()                                # doc comment after `omit ... in`
    starts = sorted(set(raw_starts))
    blocks = []
    for a, z in zip(starts, starts[1:] + [len(lines)]):
        b = Block("\n".join(lines[a:z]), a + 1, file=file)
        _parse(b); blocks.append(b)
    _scopes(blocks)
    return blocks


def _scopes(blocks):
    stack = [("", [])]                                      # (namespace part, commands)
    for b in blocks:
        b.scope = [c for _, cs in stack for c in cs]
        ns = ".".join(p for p, _ in stack if p)
        m = mask(b.text)
        if b.kind == "namespace":
            stack.append((m.split("namespace", 1)[1].split()[0], []))
        elif b.kind == "section":
            stack.append(("", []))
        elif b.kind == "end" and len(stack) > 1:
            stack.pop()
        elif b.kind in ("open", "variable", "universe", "local", "include", "omit", "set_option") and not b.in_prefix:
            stack[-1][1].append("\n".join(l for l in b.text.split("\n") if l.strip()))
        if b.name:
            b.full = b.name[7:] if b.name.startswith("_root_.") else (ns + "." if ns else "") + b.name


class Repo:
    def __init__(self, root, lib="SLT"):
        self.root, self.lib, self.files, self.imports = root, lib, {}, {}
        self.extra_import = None
        for d, _, fs in os.walk(os.path.join(root, lib)):
            for f in sorted(fs):
                if f.endswith(".lean"):
                    rel = os.path.relpath(os.path.join(d, f), root)
                    src = open(os.path.join(root, rel), encoding="utf-8").read()
                    self.files[rel] = read_blocks(src, rel)
                    self.imports[rel] = [p for p in (x.replace(".", "/") + ".lean" for x in re.findall(
                        r"^(?:public )?import\s+(%s\.\S+)" % lib, mask(src), re.M))]
        self.by_last = {}
        for bs in self.files.values():
            for b in bs:
                if b.kind in DECL and b.full:
                    self.by_last.setdefault(b.full.split(".")[-1], []).append(b)
        self._up = {}

    def upstream(self, rel):
        """Files transitively imported by rel."""
        if rel not in self._up:
            seen, todo = set(), list(self.imports.get(rel, []))
            while todo:
                f = todo.pop()
                if f in self.files and f not in seen:
                    seen.add(f); todo += self.imports[f]
            self._up[rel] = seen
        return self._up[rel]

    def mentions(self, text, file, line, exclude=""):
        """Repo declarations named in `text` and visible at file:line, in order
        of appearance. Ambiguous short names are skipped unless one matches better."""
        up, out = self.upstream(file), []
        for t in re.finditer(IDENT, mask(text)):
            word = t.group()
            if t.start() and mask(text)[t.start() - 1] == ".":
                word = word.split(".")[-1]
            parts = word.split(".")
            for last in range(len(parts), 0, -1):           # `foo.symm` should still find `foo`
                w = ".".join(parts[:last])
                hits = [b for b in self.by_last.get(parts[last - 1], [])
                        if (b.full == w or b.full.endswith("." + w))
                        and (b.file in up or (b.file == file and b.line < line))
                        and not (b.private and b.file != file) and b.full != exclude]
                same = [b for b in hits if b.file == file] or hits
                if len(same) == 1:
                    if same[0] not in out:
                        out.append(same[0])
                    break
        return out

    def signature(self, b):
        """What a reader needs: full text for definitions, statement for theorems."""
        if b.stmt:
            return b.stmt
        return b.text.strip()


def open_repo(cfg):
    r = Repo(cfg["repo"], cfg["lib"])
    if not r.files:
        raise SystemExit(f"no Lean files under {cfg['repo']}/{cfg['lib']}. Run setup.sh first.")
    r.extra_import = cfg["lean"].get("extra_import")
    return r


def proof_lines(p):
    return sum(1 for l in mask(p).split("\n") if l.strip())
