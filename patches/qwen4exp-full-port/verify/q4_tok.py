"""Tiny CLI over tools/strata_tokenizer.py for the qwen4exp smoke test: encode a file / decode an id list."""
import re
import sys

sys.path.insert(0, "/home/inex/PolyStrata/terminal/tools")
from strata_tokenizer import Tokenizer

mode, gguf, src = sys.argv[1], sys.argv[2], sys.argv[3]
tok = Tokenizer.from_gguf(gguf)
if mode == "encode":
    text = open(src, encoding="utf-8").read().rstrip("\n")
    print(",".join(str(i) for i in tok.encode(text, parse_special=True)))
else:
    # the engine's stdout can carry INFO lines too: keep only lines that are pure id lists
    ids = []
    for line in open(src, encoding="utf-8"):
        s = line.strip()
        if s and re.fullmatch(r"[0-9][0-9,\s]*", s):
            ids += [int(x) for x in s.replace(",", " ").split()]
    print(tok.decode(ids), end="")
