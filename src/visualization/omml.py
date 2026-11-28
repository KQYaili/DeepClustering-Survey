"""Pure-Python LaTeX to PowerPoint native OMML (<a14:m><m:oMath>) converter.

Generates editable DrawingML math elements (<a14:m><m:oMath>...</m:oMath></a14:m>)
directly from inline LaTeX strings ($...$) using only Python's standard library
and lxml, so slide builds are deterministic across Windows PowerPoint and Linux CI.
"""

from __future__ import annotations

import re
from lxml import etree as ET

NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_A14 = "http://schemas.microsoft.com/office/drawing/2010/main"
NS_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"

_NSMAP = {"a": NS_A, "a14": NS_A14, "m": NS_M}

# Command -> (Unicode text, upright Roman plain style)
SYMBOLS: dict[str, tuple[str, bool]] = {
    # lowercase Greek (rendered italic by Cambria Math when plain=False)
    "alpha": ("\u03b1", False),
    "beta": ("\u03b2", False),
    "gamma": ("\u03b3", False),
    "delta": ("\u03b4", False),
    "epsilon": ("\u03f5", False),
    "varepsilon": ("\u03b5", False),
    "zeta": ("\u03b6", False),
    "eta": ("\u03b7", False),
    "theta": ("\u03b8", False),
    "vartheta": ("\u03d1", False),
    "iota": ("\u03b9", False),
    "kappa": ("\u03ba", False),
    "lambda": ("\u03bb", False),
    "mu": ("\u03bc", False),
    "nu": ("\u03bd", False),
    "xi": ("\u03be", False),
    "pi": ("\u03c0", False),
    "rho": ("\u03c1", False),
    "sigma": ("\u03c3", False),
    "tau": ("\u03c4", False),
    "upsilon": ("\u03c5", False),
    "phi": ("\u03d5", False),
    "varphi": ("\u03c6", False),
    "chi": ("\u03c7", False),
    "psi": ("\u03c8", False),
    "omega": ("\u03c9", False),
    # uppercase Greek (upright Roman by convention in math)
    "Gamma": ("\u0393", True),
    "Delta": ("\u0394", True),
    "Theta": ("\u0398", True),
    "Lambda": ("\u039b", True),
    "Xi": ("\u039e", True),
    "Pi": ("\u03a0", True),
    "Sigma": ("\u03a3", True),
    "Phi": ("\u03a6", True),
    "Psi": ("\u03a8", True),
    "Omega": ("\u03a9", True),
    # operators, relations & arrows
    "cdot": ("\u00b7", True),
    "times": ("\u00d7", True),
    "div": ("\u00f7", True),
    "pm": ("\u00b1", True),
    "mp": ("\u2213", True),
    "odot": ("\u2299", True),
    "oplus": ("\u2295", True),
    "otimes": ("\u2297", True),
    "le": ("\u2264", True),
    "leq": ("\u2264", True),
    "ge": ("\u2265", True),
    "geq": ("\u2265", True),
    "neq": ("\u2260", True),
    "ne": ("\u2260", True),
    "approx": ("\u2248", True),
    "sim": ("\u223c", True),
    "equiv": ("\u2261", True),
    "in": ("\u2208", True),
    "notin": ("\u2209", True),
    "subset": ("\u2282", True),
    "subseteq": ("\u2286", True),
    "cup": ("\u222a", True),
    "cap": ("\u2229", True),
    "setminus": ("\u2216", True),
    "forall": ("\u2200", True),
    "exists": ("\u2203", True),
    "infty": ("\u221e", True),
    "partial": ("\u2202", False),
    "nabla": ("\u2207", True),
    "to": ("\u2192", True),
    "rightarrow": ("\u2192", True),
    "leftarrow": ("\u2190", True),
    "leftrightarrow": ("\u2194", True),
    "mapsto": ("\u21a6", True),
    "Rightarrow": ("\u21d2", True),
    "implies": ("\u21d2", True),
    "Leftrightarrow": ("\u21d4", True),
    "iff": ("\u21d4", True),
    "mid": ("|", True),
    "parallel": ("\u2225", True),
    "|": ("\u2016", True),
    "langle": ("\u27e8", True),
    "rangle": ("\u27e9", True),
    "sum": ("\u2211", True),
    "prod": ("\u220f", True),
    "ell": ("\u2113", False),
    "ldots": ("\u2026", True),
    "cdots": ("\u22ef", True),
    # named functions (upright Roman)
    "log": ("log", True),
    "ln": ("ln", True),
    "exp": ("exp", True),
    "max": ("max", True),
    "min": ("min", True),
    "arg": ("arg", True),
    "sup": ("sup", True),
    "inf": ("inf", True),
    "sin": ("sin", True),
    "cos": ("cos", True),
    "tr": ("tr", True),
    "det": ("det", True),
    "diag": ("diag", True),
    # escaped punctuation & spacing
    "{": ("{", True),
    "}": ("}", True),
    "%": ("%", True),
    "_": ("_", True),
    "&": ("&", True),
    ",": ("\u2009", True),
    ";": ("\u2004", True),
    " ": (" ", True),
    "quad": ("\u2003", True),
}

BLACKBOARD = {"R": "\u211d", "N": "\u2115", "Z": "\u2124", "E": "\U0001d53c", "P": "\u2119", "Q": "\u211a"}
CALLIGRAPHIC = {"N": "\U0001d4a9", "L": "\u2112", "P": "\U0001d4ab", "D": "\U0001d49f", "O": "\U0001d4aa"}
ACCENTS = {"hat": "\u0302", "tilde": "\u0303", "bar": "\u0304", "vec": "\u20d7"}


def _el(tag: str, **attrib) -> ET._Element:
    ns, local = tag.split(":", 1)
    return ET.Element(f"{{{_NSMAP[ns]}}}{local}", **attrib)


def _rpr(sz_pt: float, color_hex: str, bold: bool = False) -> ET._Element:
    rpr = _el("a:rPr", lang="en-US", sz=str(int(round(sz_pt * 100))), dirty="0")
    if bold:
        rpr.set("b", "1")
    sf = _el("a:solidFill")
    sf.append(_el("a:srgbClr", val=color_hex.lstrip("#")))
    rpr.append(sf)
    for t in ("latin", "ea", "cs"):
        el = _el(f"a:{t}")
        el.set("typeface", "Cambria Math")
        rpr.append(el)
    return rpr


def _ctrl_pr(sz_pt: float, color_hex: str, bold: bool = False) -> ET._Element:
    cp = _el("m:ctrlPr")
    cp.append(_rpr(sz_pt, color_hex, bold))
    return cp


def _m_run(text: str, sz_pt: float, color_hex: str, bold: bool = False, plain: bool = False) -> ET._Element:
    mr = _el("m:r")
    if plain:
        mrpr = _el("m:rPr")
        mrpr.append(_el("m:sty", **{f"{{{NS_M}}}val": "b" if bold else "p"}))
        mr.append(mrpr)
    mr.append(_rpr(sz_pt, color_hex, bold))
    mt = _el("m:t")
    if text != text.strip():
        mt.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    mt.text = text
    mr.append(mt)
    return mr


class _Parser:
    def __init__(self, src: str, sz_pt: float, color_hex: str, bold: bool):
        self.src = src
        self.n = len(src)
        self.pos = 0
        self.sz = sz_pt
        self.col = color_hex
        self.bold = bold

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.src[self.pos].isspace():
            self.pos += 1

    def parse_seq(self, stop_ch: str | None = None) -> list[ET._Element]:
        out: list[ET._Element] = []
        while self.pos < self.n:
            self._skip_ws()
            if self.pos >= self.n:
                break
            ch = self.src[self.pos]
            if stop_ch and ch == stop_ch:
                self.pos += 1
                break
            if ch == "}":
                break
            atom = self._parse_atom_with_scripts()
            if atom is not None:
                out.extend(atom if isinstance(atom, list) else [atom])
        return out

    def _parse_group_or_atom(self) -> list[ET._Element]:
        self._skip_ws()
        if self.pos >= self.n:
            return []
        if self.src[self.pos] == "{":
            self.pos += 1
            return self.parse_seq(stop_ch="}")
        el = self._parse_primary()
        return [] if el is None else (el if isinstance(el, list) else [el])

    def _parse_atom_with_scripts(self) -> list[ET._Element] | ET._Element | None:
        base = self._parse_primary()
        if base is None:
            return None
        sub_nodes = None
        sup_nodes = None
        while True:
            self._skip_ws()
            if self.pos >= self.n:
                break
            if self.src[self.pos] == "_" and sub_nodes is None:
                self.pos += 1
                sub_nodes = self._parse_group_or_atom()
            elif self.src[self.pos] == "^" and sup_nodes is None:
                self.pos += 1
                sup_nodes = self._parse_group_or_atom()
            else:
                break

        base_list = base if isinstance(base, list) else [base]
        if sub_nodes is None and sup_nodes is None:
            return base_list

        def _wrap(tag: str, pr_tag: str, slots: list[tuple[str, list[ET._Element]]]) -> ET._Element:
            node = _el(tag)
            pr = _el(pr_tag)
            pr.append(_ctrl_pr(self.sz, self.col, self.bold))
            node.append(pr)
            for s_tag, items in slots:
                box = _el(s_tag)
                for it in items:
                    box.append(it)
                node.append(box)
            return node

        if sub_nodes is not None and sup_nodes is not None:
            return _wrap("m:sSubSup", "m:sSubSupPr", [("m:e", base_list), ("m:sub", sub_nodes), ("m:sup", sup_nodes)])
        if sub_nodes is not None:
            return _wrap("m:sSub", "m:sSubPr", [("m:e", base_list), ("m:sub", sub_nodes)])
        return _wrap("m:sSup", "m:sSupPr", [("m:e", base_list), ("m:sup", sup_nodes)])

    def _read_braced_plain(self) -> str:
        self._skip_ws()
        if self.pos < self.n and self.src[self.pos] == "{":
            self.pos += 1
            start = self.pos
            depth = 1
            while self.pos < self.n and depth > 0:
                if self.src[self.pos] == "{":
                    depth += 1
                elif self.src[self.pos] == "}":
                    depth -= 1
                    if depth == 0:
                        txt = self.src[start:self.pos]
                        self.pos += 1
                        return txt
                self.pos += 1
            return self.src[start:]
        if self.pos < self.n:
            ch = self.src[self.pos]
            self.pos += 1
            return ch
        return ""

    def _parse_primary(self) -> list[ET._Element] | ET._Element | None:
        self._skip_ws()
        if self.pos >= self.n:
            return None
        ch = self.src[self.pos]

        if ch == "{":
            self.pos += 1
            return self.parse_seq(stop_ch="}")

        if ch == "\\":
            self.pos += 1
            if self.pos >= self.n:
                return None
            nxt = self.src[self.pos]
            if not nxt.isalpha():
                self.pos += 1
                sym, plain = SYMBOLS.get(nxt, (nxt, True))
                return _m_run(sym, self.sz, self.col, self.bold, plain=plain)
            m = re.match(r"[A-Za-z]+", self.src[self.pos:])
            assert m is not None
            cmd = m.group(0)
            self.pos += len(cmd)

            if cmd == "frac":
                num = self._parse_group_or_atom()
                den = self._parse_group_or_atom()
                f = _el("m:f")
                fpr = _el("m:fPr")
                fpr.append(_ctrl_pr(self.sz, self.col, self.bold))
                f.append(fpr)
                mn, md = _el("m:num"), _el("m:den")
                for it in num:
                    mn.append(it)
                for it in den:
                    md.append(it)
                f.extend([mn, md])
                return f

            if cmd in ACCENTS:
                target = self._parse_group_or_atom()
                acc = _el("m:acc")
                apr = _el("m:accPr")
                apr.append(_el("m:chr", **{f"{{{NS_M}}}val": ACCENTS[cmd]}))
                apr.append(_ctrl_pr(self.sz, self.col, self.bold))
                acc.append(apr)
                me = _el("m:e")
                for it in target:
                    me.append(it)
                acc.append(me)
                return acc

            if cmd in ("mathrm", "text", "operatorname", "mathbf"):
                raw = self._read_braced_plain().replace(r"\text{-}", "-").replace(r"\,", "\u2009")
                return _m_run(raw, self.sz, self.col, bold=self.bold or (cmd == "mathbf"), plain=True)

            if cmd == "mathbb":
                raw = self._read_braced_plain()
                mapped = "".join(BLACKBOARD.get(c, c) for c in raw)
                return _m_run(mapped, self.sz, self.col, self.bold, plain=True)

            if cmd == "mathcal":
                raw = self._read_braced_plain()
                mapped = "".join(CALLIGRAPHIC.get(c, c) for c in raw)
                return _m_run(mapped, self.sz, self.col, self.bold, plain=True)

            if cmd in ("left", "right"):
                self._skip_ws()
                if self.pos < self.n:
                    if self.src[self.pos:self.pos + 2] == r"\|":
                        self.pos += 2
                        return _m_run("\u2016", self.sz, self.col, self.bold, plain=True)
                    if self.src[self.pos:self.pos + 2] in (r"\{", r"\}"):
                        c = self.src[self.pos + 1]
                        self.pos += 2
                        return _m_run(c, self.sz, self.col, self.bold, plain=True)
                    if self.src[self.pos] == ".":
                        self.pos += 1
                        return []
                    c = self.src[self.pos]
                    self.pos += 1
                    return _m_run(c, self.sz, self.col, self.bold, plain=True)
                return []

            sym, plain = SYMBOLS.get(cmd, (cmd, True))
            return _m_run(sym, self.sz, self.col, self.bold, plain=plain)

        if ch.isdigit():
            m = re.match(r"[0-9]+(?:\.[0-9]+)?", self.src[self.pos:])
            assert m is not None
            txt = m.group(0)
            self.pos += len(txt)
            return _m_run(txt, self.sz, self.col, self.bold, plain=True)

        if ch.isalpha():
            self.pos += 1
            return _m_run(ch, self.sz, self.col, self.bold, plain=False)

        self.pos += 1
        out_ch = "\u2212" if ch == "-" else ch
        return _m_run(out_ch, self.sz, self.col, self.bold, plain=True)


def build_inline_omath(latex: str, sz_pt: float, color_hex: str, bold: bool = False) -> ET._Element:
    """Convert inline LaTeX expression into an <a14:m><m:oMath> element for a DrawingML paragraph."""
    a14m = _el("a14:m")
    omath = ET.SubElement(a14m, f"{{{NS_M}}}oMath")
    for node in _Parser(latex, sz_pt, color_hex, bold).parse_seq():
        omath.append(node)
    return a14m


_MATH_SPLIT = re.compile(r"(?<!\\)\$([^$]+)\$")


def split_inline_math(text: str) -> list[tuple[str, str]]:
    """Split a string into ('text', s) and ('math', latex) pieces, honoring '\\$' escapes."""
    pieces: list[tuple[str, str]] = []
    pos = 0
    for m in _MATH_SPLIT.finditer(text):
        if m.start() > pos:
            pieces.append(("text", text[pos:m.start()].replace(r"\$", "$")))
        pieces.append(("math", m.group(1)))
        pos = m.end()
    if pos < len(text):
        pieces.append(("text", text[pos:].replace(r"\$", "$")))
    return pieces


def split_runs_with_math(para) -> list[tuple[str, str, dict]]:
    """Expand a paragraph spec (string with **bold** & $math$, or run tuple list) into
    (kind='text'|'math', value, overrides) triples without letting '*' inside $...$ break **bold**."""
    if isinstance(para, list):
        base_runs = [(r, {}) if isinstance(r, str) else r for r in para]
    else:
        # Mask math spans while splitting **bold** markers so e.g. $q^*$ inside strings cannot interfere.
        math_slots: list[str] = []

        def _mask(m: re.Match) -> str:
            math_slots.append(m.group(0))
            return f"\x00M{len(math_slots) - 1}\x00"

        masked = _MATH_SPLIT.sub(_mask, para)
        parts = re.split(r"(\*\*[^*]+\*\*)", masked)
        base_runs = []
        for p in parts:
            if not p:
                continue
            over = {"bold": True} if p.startswith("**") else {}
            raw = p[2:-2] if p.startswith("**") else p
            raw = re.sub(r"\x00M(\d+)\x00", lambda mm: math_slots[int(mm.group(1))], raw)
            base_runs.append((raw, over))

    out: list[tuple[str, str, dict]] = []
    for raw_text, over in base_runs:
        for kind, val in split_inline_math(raw_text):
            if val:
                out.append((kind, val, over))
    return out
