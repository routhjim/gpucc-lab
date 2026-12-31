"""Small C text helpers for scripts/llmrw: functions and loops of a C file, found without a parser.

Everything works on a "blanked" copy of the text (comments, string and character literals and
preprocessor lines replaced by spaces of the same length), so offsets into the blanked copy are
offsets into the original.
"""
import hashlib, re

KW = {"if", "for", "while", "do", "else", "switch", "case", "default", "return", "goto", "break", "continue", "sizeof"}
NOT_FN = KW | {"__attribute__", "__asm__", "asm", "__extension__", "_Static_assert", "__typeof__", "typeof", "__declspec",
               "_Alignas", "__alignof__", "_Alignof"}


def blank(text, markers=None):
    """Blank comments, literals and directive lines. markers (a list), when given, receives
    (offset, file name) for every preprocessor line marker `# 12 "file"`."""
    out = list(text)
    n = len(text)
    i = 0
    bol = True
    while i < n:
        c = text[i]
        if c == "\n":
            bol = True; i += 1; continue
        if bol and c in " \t":
            i += 1; continue
        if bol and c == "#":
            j = i
            while j < n and text[j] != "\n":
                if text[j] == "\\" and j + 1 < n and text[j + 1] == "\n":
                    j += 2; continue
                j += 1
            if markers is not None:
                m = re.match(r'#\s*(?:line\s+)?\d+\s+"([^"]*)"', text[i:j])
                if m:
                    markers.append((i, m.group(1)))
            for k in range(i, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j; continue
        bol = False
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j; continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = " "
            i = j; continue
        if c == '"' or c == "'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                if text[j] == "\\":
                    j += 1
                j += 1
            for k in range(i + 1, min(j, n)):
                out[k] = " "
            i = j + 1; continue
        i += 1
    b = "".join(out)
    # `extern "C" {` inside #ifdef __cplusplus is not a block of C
    return re.sub(r'extern\s+"\s*"\s*\{', lambda m: " " * len(m.group(0)), b)


def blank_else(text, b):
    """b with those `#else` / `#elif` branches blanked whose braces do not balance, so that braces are
    counted once when both branches of an `#if` open the same block (`#if A` / `if( x ){` / `#else` /
    `if( y ){` / `#endif`). A balanced branch (a whole function under `#else`) is kept. Offsets are unchanged."""
    lines = text.split("\n")
    segs, pos = [], 0
    for line in lines:
        segs.append(b[pos:pos + len(line)])
        pos += len(line) + 1
    stack = []          # per open conditional: the line numbers of its #if / #elif / #else
    for k, line in enumerate(lines):
        m = re.match(r"[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b", line)
        if not m or segs[k].strip():
            continue
        kw = m.group(1)
        if kw in ("if", "ifdef", "ifndef"):
            stack.append([k])
        elif kw in ("elif", "else"):
            if stack:
                stack[-1].append(k)
        elif stack:
            starts = stack.pop() + [k]
            for a, e in zip(starts[1:-1], starts[2:]):
                seg = "".join(segs[a + 1:e])
                if seg.count("{") != seg.count("}"):
                    for j in range(a + 1, e):
                        segs[j] = " " * len(segs[j])
    return "\n".join(segs)


def match_close(b, i):
    """Offset of the bracket closing the one at b[i] (len(b) when unbalanced)."""
    d = 0
    for m in re.finditer(r"[(){}\[\]]", b[i:]):
        c = m.group(0)
        if c in "({[":
            d += 1
        else:
            d -= 1
            if d == 0:
                return i + m.start()
    return len(b)


class Fn:
    def __init__(self, name, start, lb, rb):
        self.name, self.start, self.lb, self.rb = name, start, lb, rb   # start of the definition, `{`, `}`

    @property
    def end(self):
        return self.rb + 1


def functions(b):
    """Function definitions of blanked text b, in order."""
    out = []
    depth = 0
    lb = -1
    name = None
    start = 0
    for m in re.finditer(r"[{}]", b):
        c, o = m.group(0), m.start()
        if c == "{":
            if depth == 0:
                lb, name = o, None
                j = o - 1
                while j >= 0 and b[j].isspace():
                    j -= 1
                if j >= 0 and b[j] == ";":
                    # K&R definition `f(a, b) int a; double *b; {`: step back over the parameter declarations
                    k = j
                    while k >= 0 and b[k] not in "){}=":
                        k -= 1
                    if k >= 0 and b[k] == ")":
                        j = k
                # walk back over `( ... )` groups (parameter list, trailing attributes) to the name
                while j >= 0 and b[j] == ")":
                    d = 0
                    while j >= 0:
                        if b[j] == ")":
                            d += 1
                        elif b[j] == "(":
                            d -= 1
                            if d == 0:
                                break
                        j -= 1
                    k = j - 1
                    while k >= 0 and b[k].isspace():
                        k -= 1
                    e = k + 1
                    while k >= 0 and (b[k].isalnum() or b[k] in "_$"):
                        k -= 1
                    ident = b[k + 1:e]
                    if ident and ident not in NOT_FN and not ident[0].isdigit():
                        name = ident
                        # the definition starts after the previous `;` or `}` at depth 0
                        s = k
                        while s >= 0 and b[s] not in ";}":
                            s -= 1
                        start = s + 1
                        while start < o and b[start].isspace():
                            start += 1
                        break
                    if not ident:
                        break
                    j = k
                    while j >= 0 and b[j].isspace():
                        j -= 1
            depth += 1
        else:
            depth -= 1
            if depth == 0 and name:
                out.append(Fn(name, start, lb, o))
            if depth < 0:
                depth = 0
    return out


def find_function(text, b, name, fns=None):
    """The definition of `name` in text (b = blank(text)): from functions(b) when that scan finds it,
    otherwise by a direct search (large files in which conditional compilation unbalances the braces).
    The start is moved past preprocessor lines that lie between the previous declaration and the
    signature (`#if X` / `__attribute__((..))` / `#endif` in front of a definition stay in the file)."""
    cand = None
    for f in (fns if fns is not None else functions(b)):
        if f.name == name:
            cand = Fn(f.name, f.start, f.lb, f.rb)
            break
    if cand is None:
        for m in re.finditer(r"\b%s\s*\(" % re.escape(name), b):
            rp = match_close(b, m.end() - 1)
            j = rp + 1
            while j < len(b) and b[j].isspace():
                j += 1
            if j >= len(b) or b[j] != "{":
                continue
            s = m.start() - 1
            while s >= 0 and b[s] not in ";}{":
                s -= 1
            if s >= 0 and b[s] == "{":
                continue
            start = s + 1
            while start < j and b[start].isspace():
                start += 1
            cand = Fn(name, start, j, match_close(b, j))
            break
    if cand is None:
        return None
    pos = cand.start
    for m in re.finditer(r"^[ \t]*#[^\n]*(?:\\\n[^\n]*)*\n", text[cand.start:cand.lb], re.M):
        if not b[cand.start + m.start():cand.start + m.end()].strip():
            pos = cand.start + m.end()
    while pos < cand.lb and b[pos].isspace():
        pos += 1
    cand.start = pos
    return cand


class Loop:
    def __init__(self, kind, off, end, depth, parent):
        self.kind, self.off, self.end, self.depth, self.parent = kind, off, end, depth, parent
        self.inner = []      # loops directly inside
        self.var = ""
        self.header = ""

    @property
    def innermost(self):
        return not self.inner


def _stmt_end(b, i, lim):
    """Offset just past the statement starting at or after b[i]."""
    while i < lim and b[i].isspace():
        i += 1
    if i >= lim:
        return lim
    if b[i] == "{":
        return min(match_close(b, i) + 1, lim)
    m = re.match(r"(for|while|switch|if|do|else)\b", b[i:])
    if m:
        kw = m.group(1)
        j = i + len(kw)
        if kw in ("for", "while", "switch", "if"):
            while j < lim and b[j].isspace():
                j += 1
            if j < lim and b[j] == "(":
                j = match_close(b, j) + 1
            e = _stmt_end(b, j, lim)
            if kw == "if":
                k = e
                while k < lim and b[k].isspace():
                    k += 1
                if re.match(r"else\b", b[k:]):
                    e = _stmt_end(b, k + 4, lim)
            return e
        if kw == "do":
            e = _stmt_end(b, j, lim)
            k = b.find(";", e)
            return lim if k < 0 else k + 1
        return _stmt_end(b, j, lim)
    # expression statement: to the `;` at bracket depth 0
    d = 0
    while i < lim:
        c = b[i]
        if c in "({[":
            d += 1
        elif c in ")}]":
            d -= 1
            if d < 0:
                return i
        elif c == ";" and d == 0:
            return i + 1
        i += 1
    return lim


def loops(b, fn):
    """All loops of function fn (pre-order), with nesting."""
    out = []
    stack = []
    closing_while = set()   # offsets of the `while` that ends a do statement
    for m in re.finditer(r"\b(for|while|do)\b", b[fn.lb:fn.rb]):
        off = fn.lb + m.start()
        kw = m.group(1)
        if off in closing_while:
            continue
        if kw == "do":
            body_end = _stmt_end(b, off + 2, fn.rb)
            k = body_end
            while k < fn.rb and b[k].isspace():
                k += 1
            if re.match(r"while\b", b[k:]):
                closing_while.add(k)
            end = _stmt_end(b, off, fn.rb)
        else:
            end = _stmt_end(b, off, fn.rb)
        while stack and off >= stack[-1].end:
            stack.pop()
        lp = Loop(kw, off, end, len(stack), stack[-1] if stack else None)
        j = off + len(kw)
        while j < fn.rb and b[j].isspace():
            j += 1
        if kw != "do" and j < fn.rb and b[j] == "(":
            lp.header = " ".join(b[j:match_close(b, j) + 1].split())
            mv = re.match(r"\(\s*(?:[A-Za-z_][\w\s\*]*?\s+)?([A-Za-z_]\w*)\s*=", lp.header)
            if kw == "for" and mv:
                lp.var = mv.group(1)
        if stack:
            stack[-1].inner.append(lp)
        stack.append(lp)
        out.append(lp)
    return out


def norm(text):
    """Function text with comments gone and white space collapsed: what the hash is taken of."""
    t = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    t = re.sub(r"//[^\n]*", " ", t)
    return " ".join(t.split())


def fhash(text):
    return hashlib.sha256(norm(text).encode("utf-8", "replace")).hexdigest()[:20]


def line_of(text, off):
    return text.count("\n", 0, off) + 1


def code_line_in_fn(text, fn, off):
    """Line of `off` counted in lines that have code on them, from the function's opening brace
    (+0): the site key of docs/profile.md."""
    seg = text[fn.lb:off]
    lines = seg.split("\n")
    return sum(1 for ln in lines[:-1] if ln.strip()) if lines else 0
