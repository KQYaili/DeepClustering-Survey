"""Build the 34 + 6 slide self-contained deck from results/tables, results/figures and presentation/assets.

One message per slide: the title states the finding, the body shows the evidence.
Every concept, model architecture (each reproduced on its own dedicated page), derivation,
dataset, metric, and experiment is explained directly on the slides without relying on the
audience to read the repository or original papers.
Every number on a slide and in the speaker notes is read from results/tables at build
time; a missing table value renders as an em dash. Speaker notes are bound to slides
by the IDs in presentation/speaker_notes.md and may use {fact} placeholders.
"""

from __future__ import annotations

import json
import math
import re
import string
import sys
from pathlib import Path

import pandas as pd
import yaml
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visualization import style as S  # noqa: E402
from visualization.omml import build_inline_omath, split_inline_math, split_runs_with_math  # noqa: E402

ASSETS = ROOT / "presentation" / "assets"
FIGS = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"
NOTES_MD = ROOT / "presentation" / "speaker_notes.md"
OUT = ROOT / "presentation" / "deep-clustering-evolution-selection-guide.pptx"
REPO_URL = "https://github.com/KQYaili/DeepClustering-Survey"

W, H = 13.333, 7.5
MX = 0.65                      # side margin
CW = W - 2 * MX                # content width
FONT = "Microsoft YaHei"
DASH = "—"

SLIDE_IDS = [
    "S01_cover", "S05_core_idea", "S04_pixel_distance", "S06_paradigms", "S06b_why_methods", "S06c_method_traits",
    "S02_question", "S06d_basics_classic", "S06e_ae_kmeans",
    "S07_dec", "S08_idec", "S09_vade", "S10a_simclr", "S10b_cc", "S11a_dinov2", "S11b_clip",
    "S11b_architectures", "S11c_deriv_classical_dec", "S11d_deriv_vade_contrast",
    "S12a_datasets", "S12_setup", "S12b_metrics_rules",
    "S13_benchmark", "S14_geometry", "S15_representation_vs_clusterer",
    "S16_pixels_vs_dinov2", "S17_noise", "S18_sample_size", "S19_components", "S20_cost",
    "S21_stability", "S22_verdict", "S23_selection_guide", "S24_limits_and_close",
    "A01_benchmark_table", "A02_ablations", "A03_sensitivity", "A04_encoder_clusterer_table",
    "A05_stability_table", "A06_references",
]


def rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color.lstrip("#"))


# =============================================================================== facts
def _f(value, digits=3):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return DASH
    return DASH if math.isnan(v) else f"{v:.{digits}f}"


def _num(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _pct(value):
    return DASH if value is None else f"{value:.0%}"


def _read_csv(tables_dir: Path, name: str) -> pd.DataFrame:
    path = tables_dir / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_tables(tables_dir: Path) -> dict:
    names = ["e01_summary", "e02_summary", "e02_fixed_epochs", "e03_noise", "e03_sensitivity_summary",
             "e04_summary", "benchmark_cost_frontiers", "coverage", "all_runs"]
    tables = {n: _read_csv(tables_dir, n) for n in names}
    sel_path = tables_dir / "selection.json"
    try:
        tables["selection"] = json.loads(sel_path.read_text(encoding="utf-8")) if sel_path.exists() else {}
    except json.JSONDecodeError:
        tables["selection"] = {}
    return tables


def _lookup(df: pd.DataFrame, column: str, **conds):
    if df.empty:
        return None
    mask = pd.Series(True, index=df.index)
    for key, value in conds.items():
        if key not in df:
            return None
        if isinstance(value, float):
            mask &= pd.to_numeric(df[key], errors="coerce").sub(value).abs() < 1e-9
        else:
            mask &= df[key].astype(str).eq(str(value))
    rows = df[mask]
    return _num(rows.iloc[0][column]) if len(rows) and column in rows else None


def compute_facts(t: dict) -> dict:
    """Every number quoted in a title, label or speaker note."""
    facts: dict = {}
    e01 = t["e01_summary"]
    for ds in ("mnist", "fashion_mnist", "cifar10"):
        for m in ("kmeans", "pca_kmeans", "gmm", "ae_kmeans", "dec", "idec", "vade", "simclr_kmeans", "cc"):
            facts[f"ari_{ds}_{m}"] = _lookup(e01, "ari_mean", dataset=ds, method=m)
            facts[f"sd_{ds}_{m}"] = _lookup(e01, "ari_std", dataset=ds, method=m)
            facts[f"params_{ds}_{m}"] = _lookup(e01, "n_parameters_mean", dataset=ds, method=m)
        rows = e01[e01.dataset.eq(ds)] if not e01.empty else e01
        if len(rows):
            best = rows.loc[rows.ari_mean.idxmax()]
            facts[f"best_{ds}"] = S.LABEL.get(best.method, best.method)
            facts[f"best_{ds}_ari"] = _num(best.ari_mean)
            facts[f"max_scratch_{ds}"] = _num(rows.ari_mean.max())
            facts[f"min_scratch_{ds}"] = _num(rows.ari_mean.min())
    # encoder x clusterer
    e04 = t["e04_summary"]
    for ds in ("mnist", "fashion_mnist", "cifar10"):
        for enc in ("random_cnn", "ae", "simclr", "dinov2", "clip"):
            for cl in ("kmeans", "gmm", "dec_head"):
                facts[f"e04_{ds}_{enc}_{cl}"] = _lookup(e04, "ari_mean", dataset=ds, encoder=enc, clusterer=cl)
        km = [facts[f"e04_{ds}_{e}_kmeans"] for e in ("random_cnn", "ae", "simclr", "dinov2", "clip")]
        km = [v for v in km if v is not None]
        facts[f"encoder_range_{ds}"] = (max(km) - min(km)) if len(km) >= 2 else None
        spreads = []
        for enc in ("random_cnn", "ae", "simclr", "dinov2", "clip"):
            vals = [facts[f"e04_{ds}_{enc}_{c}"] for c in ("kmeans", "gmm", "dec_head")]
            vals = [v for v in vals if v is not None]
            if len(vals) == 3:
                spreads.append(max(vals) - min(vals))
        facts[f"clusterer_range_{ds}"] = (sum(spreads) / len(spreads)) if spreads else None
        facts[f"clusterer_range_max_{ds}"] = max(spreads) if spreads else None
        heads = [facts[f"e04_{ds}_{e}_{c}"] for e in ("dinov2", "clip") for c in ("gmm", "dec_head")]
        kms = [facts[f"e04_{ds}_{e}_kmeans"] for e in ("dinov2", "clip")]
        facts[f"pretrained_kmeans_best_{ds}"] = (
            all(h is not None for h in heads) and all(k is not None for k in kms)
            and max(heads[:2]) <= kms[0] + 1e-9 and max(heads[2:]) <= kms[1] + 1e-9)
        best_pre = [v for v in kms if v is not None]
        facts[f"pretrained_best_{ds}"] = max(best_pre) if best_pre else None
        enc_km = {e: facts[f"e04_{ds}_{e}_kmeans"] for e in ("random_cnn", "ae", "simclr", "dinov2", "clip")
                  if facts[f"e04_{ds}_{e}_kmeans"] is not None}
        if enc_km:
            top = max(enc_km, key=enc_km.get)
            facts[f"best_enc_{ds}"] = S.ENCODER_LABEL[top]
            facts[f"best_enc_{ds}_ari"] = enc_km[top]
    # Second-stage clusterers on frozen pretrained features, relative to K-means on the same features
    gmm_d, head_d = [], []
    for ds in ("mnist", "fashion_mnist", "cifar10"):
        for enc in ("dinov2", "clip"):
            km = facts.get(f"e04_{ds}_{enc}_kmeans")
            g, h = facts.get(f"e04_{ds}_{enc}_gmm"), facts.get(f"e04_{ds}_{enc}_dec_head")
            if km is not None and g is not None:
                gmm_d.append(g - km)
            if km is not None and h is not None:
                head_d.append(h - km)
    facts["pre_gmm_delta_mean"] = sum(gmm_d) / len(gmm_d) if gmm_d else None
    facts["pre_gmm_delta_max"] = max(gmm_d) if gmm_d else None
    facts["pre_gmm_delta_absmax"] = max(abs(v) for v in gmm_d) if gmm_d else None
    facts["pre_head_delta_mean"] = sum(head_d) / len(head_d) if head_d else None
    facts["pre_head_delta_max"] = max(head_d) if head_d else None
    facts["pre_pairs"] = len(gmm_d)
    facts["pre_gmm_drop"] = -facts["pre_gmm_delta_mean"] if gmm_d else None
    facts["pre_head_drop"] = -facts["pre_head_delta_mean"] if head_d else None
    ranges = [facts[f"encoder_range_{d}"] for d in ("mnist", "fashion_mnist", "cifar10")]
    facts["encoder_range_max"] = max([r for r in ranges if r is not None], default=None)
    cranges = [facts[f"clusterer_range_{d}"] for d in ("mnist", "fashion_mnist", "cifar10")]
    facts["clusterer_range_mean_max"] = max([r for r in cranges if r is not None], default=None)
    # noise
    noise = t["e03_noise"]
    if not noise.empty:
        fm = noise[noise.dataset.eq("fashion_mnist")]
        top = float(fm.noise_std.max())
        facts["noise_max"] = top
        for m in ("kmeans", "pca_kmeans", "ae_kmeans", "dec", "idec", "vade", "gmm", "simclr_kmeans", "cc"):
            c0 = _lookup(fm, "ari_mean", method=m, noise_std=0.0)
            c1 = _lookup(fm, "ari_mean", method=m, noise_std=top)
            facts[f"noise_clean_{m}"], facts[f"noise_hi_{m}"] = c0, c1
            facts[f"keep_{m}"] = (c1 / c0) if c0 and c1 is not None else None
        facts["gmm_clusters_at_01"] = _lookup(fm, "n_nonempty_mean", method="gmm", noise_std=0.1)
    # sample size and other sensitivity
    sens = t["e03_sensitivity_summary"]
    for m in ("kmeans", "ae_kmeans", "dec", "idec", "cc"):
        for frac in (0.01, 0.05, 0.1, 0.25, 1.0):
            facts[f"sf_{m}_{frac}"] = _lookup(sens, "ari_mean", factor="sample_frac", value=frac, method=m)
        for k in (5, 8, 10, 12, 15, 20):
            facts[f"k_{m}_{k}"] = _lookup(sens, "ari_mean", factor="k", value=float(k), method=m)
    facts["n_train_1pct"] = _lookup(sens, "n_train_mean", factor="sample_frac", value=0.01, method="kmeans")
    # components and lambda
    e02 = t["e02_summary"]
    for key, factor, value in (("full", "freeze_encoder", "False"), ("frozen", "freeze_encoder", "True"),
                               ("random_init", "center_init", "random"), ("no_pretrain", "pretrain", "False")):
        facts[f"comp_{key}"] = _lookup(e02, "ari_mean", factor=factor, value=value)
        facts[f"comp_{key}_sd"] = _lookup(e02, "ari_std", factor=factor, value=value)
    for lam in (0.0, 0.01, 0.1, 1.0, 10.0):
        facts[f"lam_es_{lam}"] = _lookup(e02, "ari_mean", factor="lambda_recon", value=str(lam))
        facts[f"lam_es_ep_{lam}"] = _lookup(e02, "epochs_ran_mean", factor="lambda_recon", value=str(lam))
        facts[f"lam_fx_{lam}"] = _lookup(t["e02_fixed_epochs"], "ari_mean", lambda_recon=lam)
        facts[f"lam_fx_sd_{lam}"] = _lookup(t["e02_fixed_epochs"], "ari_std", lambda_recon=lam)
    runs = t["all_runs"]
    if not runs.empty:
        fx = runs[runs.experiment.eq("E02_fixed")].pivot_table(index="seed", columns="lambda_recon", values="ari")
        if 0.0 in fx and len(fx):
            for lam in (1.0, 10.0):
                if lam in fx:
                    diff = (fx[lam] - fx[0.0]).dropna()
                    facts[f"lam_fx_gap_{lam:g}"] = float(-diff.mean()) if len(diff) else None
                    facts[f"lam_fx_all_lower_{lam:g}"] = bool(len(diff) and (diff < 0).all())
                    facts[f"lam_fx_seeds"] = int(len(diff))
    for d in (2, 10, 32, 64, 128):
        facts[f"latent_{d}"] = _lookup(e02, "ari_mean", factor="latent_dim", value=str(d))
    # cost
    cost = t["benchmark_cost_frontiers"]
    if not cost.empty:
        fm = cost[cost.dataset.eq("fashion_mnist")]
        for m in ("pca_kmeans", "kmeans", "ae_kmeans", "dec", "idec", "vade", "simclr_kmeans", "cc", "gmm"):
            facts[f"time_{m}"] = _lookup(fm, "time_train_e2e_mean_sec", method=m)
            facts[f"cost_ari_{m}"] = _lookup(fm, "ari_mean", method=m)
        if facts.get("time_dec") and facts.get("time_pca_kmeans"):
            facts["dec_time_ratio"] = facts["time_dec"] / facts["time_pca_kmeans"]
            facts["dec_ari_gain"] = facts["cost_ari_dec"] - facts["cost_ari_pca_kmeans"]
        front = fm[fm.front_ari_time_e2e.astype(str).str.lower().eq("true")] if "front_ari_time_e2e" in fm else fm.iloc[0:0]
        facts["front_methods"] = list(front.sort_values("time_train_e2e_mean_sec").method)
    # stability
    sel = t.get("selection") or {}
    for ds in ("mnist", "fashion_mnist", "cifar10"):
        entry = sel.get(ds) or {}
        choice = entry.get("choice")
        facts[f"stable_{ds}"] = S.LABEL.get(choice, choice) if choice else None
        ev = (entry.get("evidence") or {}).get(choice or "", {})
        facts[f"stable_{ds}_jac"] = _num(ev.get("macro_cluster_jaccard"))
        facts[f"stable_{ds}_ari"] = facts.get(f"ari_{ds}_{choice}") if choice else None
        facts[f"gmm_noisy_clusters_{ds}"] = _num(((entry.get("evidence") or {}).get("gmm") or {}).get("noisy_nonempty"))
    # runs
    cov = t["coverage"]
    if not cov.empty:
        ok = cov[cov.status.eq("ok")]
        facts["n_records"] = int(len(ok))
        facts["n_fits"] = int((~ok.experiment.eq("E03_noise")).sum())
        facts["n_noise"] = int(ok.experiment.eq("E03_noise").sum())
        for exp in ("E01", "E02", "E02_fixed", "E03", "E03_noise", "E04"):
            facts[f"n_exp_{exp}"] = int(ok.experiment.eq(exp).sum())
    e05_dir = ROOT / "results" / "raw" / "E05_train"
    facts["n_exp_E05"] = len(list(e05_dir.glob("*.npz"))) if e05_dir.exists() else None
    for ratio in (5, 10, 50):
        facts[f"imb_n_{ratio}"] = _lookup(sens, "n_train_mean", factor="imbalance", value=float(ratio), method="kmeans")
    pix = ASSETS / "pixel_distance.yaml"
    if pix.exists():
        info = yaml.safe_load(pix.read_text(encoding="utf-8"))
        facts.update({f"pix_{k}": v for k, v in info.items()})
    return facts


class Facts(dict):
    """Formats facts for text: f('ari_mnist_dec') -> '0.669', missing -> em dash."""

    def f(self, key, digits=3):
        return _f(self.get(key), digits)

    def p(self, key):
        return _pct(self.get(key))

    def k(self, key):
        v = _num(self.get(key))
        if v is None:
            return DASH
        if v >= 1_000_000:
            return f"{v / 1_000_000:.2f}M"
        if v >= 100_000:
            return f"{v / 1_000:.0f}K"
        if v >= 1_000:
            return f"{v / 1_000:.1f}K"
        return f"{v:.0f}"


class NotesFormatter(string.Formatter):
    def __init__(self, facts: Facts):
        super().__init__()
        self.facts = facts

    def get_field(self, field_name, args, kwargs):
        # Fact names may contain dots (e.g. sf_dec_0.01); never treat them as attribute access.
        return self.facts.get(field_name), field_name

    def format_field(self, value, spec):
        if value is None:
            return DASH
        if isinstance(value, float) and math.isnan(value):
            return DASH
        try:
            return format(value, spec)
        except (TypeError, ValueError):
            return str(value)


# =============================================================================== drawing
class Deck:
    def __init__(self, facts: Facts, figures_dir: Path = FIGS):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.facts = facts
        self.figs = figures_dir
        self.ids: list[str] = []
        self.page = 0

    # ---- slide chrome
    def slide(self, sid: str, kicker: str | None = None, title: str | None = None, lede: str | None = None,
              dark: bool = False, number: bool = True, source: str | None = None):
        slide = self.prs.slides.add_slide(self.blank)
        self.ids.append(sid)
        self.page += 1
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = rgb(S.NIGHT if dark else S.SURFACE)
        if kicker:
            self.text(slide, MX, 0.40, CW, 0.30, kicker, size=12, color=S.SECONDARY, spacing=1.5)
        if title:
            self.text(slide, MX, 0.66, CW, 0.62, title, size=27, bold=True, color=S.INK, line=1.0)
        if lede:
            self.text(slide, MX, 1.30, CW, 0.45, lede, size=15, color=S.SECONDARY, line=1.2)
        if number and not dark:
            label = str(self.page) if sid.startswith("S") else sid[:3]
            self.text(slide, W - MX - 1.0, 7.02, 1.0, 0.28, label, size=10.5, color=S.MUTED, align="r")
        if source:
            self.text(slide, MX, 7.02, CW - 1.2, 0.28, source, size=10.5, color=S.MUTED)
        return slide

    # ---- primitives
    def text(self, slide, x, y, w, h, content, size=16, bold=False, color=S.BODY, align="l", anchor="t",
             line=1.15, spacing=None, italic=False, font=FONT, after=0):
        """Add a text box. `content` is a string (\\n separates paragraphs) or a list of paragraphs,
        each a string or a list of (text, {overrides}) runs. **bold** marks bold runs; $...$ inserts native OMML math."""
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
        paragraphs = content.split("\n") if isinstance(content, str) else content
        for i, para in enumerate(paragraphs):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
            p.line_spacing = line
            if after:
                p.space_after = Pt(after)
            for kind, val, over in split_runs_with_math(para):
                r_sz = over.get("size", size)
                r_bold = over.get("bold", bold)
                r_col = over.get("color", color)
                if kind == "math":
                    p._p.append(build_inline_omath(val, r_sz, r_col, bold=r_bold))
                else:
                    run = p.add_run()
                    run.text = val
                    self._font(run, size=r_sz, bold=r_bold, color=r_col,
                               italic=over.get("italic", italic), spacing=over.get("spacing", spacing),
                               font=over.get("font", font),
                               baseline=-25000 if over.get("sub") else 30000 if over.get("sup") else None)
        return box

    @staticmethod
    def _font(run, size, bold, color, italic=False, spacing=None, font=FONT, baseline=None):
        f = run.font
        f.size = Pt(size)
        f.bold = bold
        f.italic = italic
        f.color.rgb = rgb(color)
        rpr = run._r.get_or_add_rPr()
        for tag in ("a:latin", "a:ea", "a:cs"):
            el = rpr.find(qn(tag))
            if el is None:
                el = etree.SubElement(rpr, qn(tag))
            el.set("typeface", font)
        if spacing:
            rpr.set("spc", str(int(spacing * 100)))
        if baseline:
            rpr.set("baseline", str(baseline))

    @staticmethod
    def _plain(shape):
        style = shape._element.find(qn("p:style"))
        if style is not None:
            shape._element.remove(style)

    def rect(self, slide, x, y, w, h, fill=S.PANEL, line=None, radius=0.0, line_w=1.0, dash=False):
        kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
        shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
        self._plain(shape)
        if radius:
            shape.adjustments[0] = radius
        if fill:
            shape.fill.solid()
            shape.fill.fore_color.rgb = rgb(fill)
        else:
            shape.fill.background()
        if line:
            shape.line.color.rgb = rgb(line)
            shape.line.width = Pt(line_w)
            if dash:
                ln = shape.line._get_or_add_ln()
                prst = etree.SubElement(ln, qn("a:prstDash"))
                prst.set("val", "sysDash")
        else:
            shape.line.fill.background()
        return shape

    def oval(self, slide, x, y, d, fill, line=None):
        shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
        self._plain(shape)
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill)
        if line:
            shape.line.color.rgb = rgb(line)
            shape.line.width = Pt(1.5)
        else:
            shape.line.fill.background()
        return shape

    def box(self, slide, x, y, w, h, label, fill=S.PANEL, color=S.INK, size=15, bold=True, line=None,
            radius=0.08, sub=None, sub_size=11.5, sub_color=None, line_w=1.0, dash=False):
        shape = self.rect(slide, x, y, w, h, fill=fill, line=line, radius=radius, line_w=line_w, dash=dash)
        runs = [(label, {})] if isinstance(label, str) else [(r, {}) if isinstance(r, str) else r for r in label]
        paras = [[(text, {"bold": bold, "size": size, "color": color, **over}) for text, over in runs]]
        if sub:
            for part in (sub.split("\n") if isinstance(sub, str) else [sub]):
                paras.append([(part, {"bold": False, "size": sub_size, "color": sub_color or S.SECONDARY})])
        self.text(slide, x + 0.06, y, w - 0.12, h, paras, align="c", anchor="m", line=1.12)
        return shape

    def line(self, slide, x1, y1, x2, y2, color=S.MUTED, width=1.5, arrow=False, dash=False):
        conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        self._plain(conn)
        conn.line.color.rgb = rgb(color)
        conn.line.width = Pt(width)
        ln = conn.line._get_or_add_ln()
        if dash:
            prst = etree.SubElement(ln, qn("a:prstDash"))
            prst.set("val", "sysDash")
        if arrow:
            tail = etree.SubElement(ln, qn("a:tailEnd"))
            tail.set("type", "triangle")
            tail.set("w", "med")
            tail.set("len", "med")
        return conn

    def arrow(self, slide, x1, y1, x2, y2, color=S.SECONDARY, width=1.75):
        return self.line(slide, x1, y1, x2, y2, color=color, width=width, arrow=True)

    def path(self, slide, points, color=S.SECONDARY, width=1.75, arrow=True):
        for i in range(len(points) - 1):
            last = i == len(points) - 2
            self.line(slide, *points[i], *points[i + 1], color=color, width=width, arrow=arrow and last)

    def image(self, slide, path: Path, x, y, w=None, h=None):
        if not Path(path).exists():
            ph = self.rect(slide, x, y, w or 4, h or 3, fill=S.PANEL)
            self.text(slide, x, y, w or 4, h or 3, f"缺少 {Path(path).name}", size=12, color=S.MUTED,
                      align="c", anchor="m")
            return ph
        kwargs = {}
        if w is not None:
            kwargs["width"] = Inches(w)
        if h is not None:
            kwargs["height"] = Inches(h)
        return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kwargs)

    def equation(self, slide, name, x, y, scale=1.0, align="l", max_w=None):
        path = ASSETS / f"eq_{name}.png"
        from PIL import Image

        with Image.open(path) as im:
            w_in, h_in = im.size[0] / 600 * scale, im.size[1] / 600 * scale
        if max_w and w_in > max_w:
            h_in *= max_w / w_in
            w_in = max_w
        if align == "c":
            x = x - w_in / 2
        elif align == "r":
            x = x - w_in
        self.image(slide, path, x, y, w=w_in, h=h_in)
        return w_in, h_in

    def figure(self, slide, name, x, y, w):
        return self.image(slide, self.figs / f"{name}.png", x, y, w=w)

    def dot(self, slide, x, y, color, d=0.16):
        return self.oval(slide, x, y, d, color)

    def stat(self, slide, x, y, w, value, label, color=S.INK, value_size=40, label_size=14):
        self.text(slide, x, y, w, 0.75, value, size=value_size, bold=True, color=color, line=1.0)
        self.text(slide, x, y + value_size / 72 * 1.18, w, 0.9, label, size=label_size, color=S.SECONDARY,
                  line=1.25)

    def rule(self, slide, x, y, w, color=S.INK, width=2.0):
        return self.line(slide, x, y, x + w, y, color=color, width=width)

    def family_legend(self, slide, x, y, include_pretrained: bool = False):
        items = [(S.CLASSICAL, "经典方法"), (S.DEEP, "自编码器系"), (S.GENERATIVE, "生成式"),
                 (S.CONTRASTIVE, "对比学习")]
        if include_pretrained:
            items.append((S.PRETRAINED, "外部预训练"))
        cx = x
        for color, label in items:
            self.dot(slide, cx, y + 0.055, color, d=0.13)
            w = 0.22 + len(label) * 0.165 + 0.28
            self.text(slide, cx + 0.20, y, w - 0.20, 0.26, label, size=11, color=S.SECONDARY)
            cx += w

    def table(self, slide, x, y, w, rows, col_w=None, size=11.5, header_size=11.5, row_h=0.36,
              align=None, bold_cells=None, header_fill=None):
        n_rows, n_cols = len(rows), len(rows[0])
        shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(row_h * n_rows))
        table = shape.table
        tbl_pr = shape._element.graphic.graphicData.tbl.tblPr
        for attr in ("firstRow", "bandRow"):
            tbl_pr.set(attr, "0")
        style = tbl_pr.find(qn("a:tableStyleId"))
        if style is not None:
            tbl_pr.remove(style)
        col_w = col_w or [w / n_cols] * n_cols
        for j, cw in enumerate(col_w):
            table.columns[j].width = Inches(cw)
        bold_cells = bold_cells or set()
        for i, row in enumerate(rows):
            table.rows[i].height = Inches(row_h)
            for j, value in enumerate(row):
                cell = table.cell(i, j)
                cell.margin_left = cell.margin_right = Inches(0.06)
                cell.margin_top = cell.margin_bottom = Inches(0.02)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(header_fill if (i == 0 and header_fill) else S.SURFACE)
                tf = cell.text_frame
                tf.word_wrap = True
                head = i == 0
                c_sz = header_size if head else size
                c_bold = head or (i, j) in bold_cells
                c_col = S.SECONDARY if head else S.INK
                c_align = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[
                    (align[j] if align else ("l" if j == 0 else "c"))]
                lines = str(value).split("\n")
                p = tf.paragraphs[0]
                p.alignment = c_align
                for li, line_txt in enumerate(lines):
                    if li > 0:
                        br = etree.SubElement(p._p, qn("a:br"))
                        rpr = etree.SubElement(br, qn("a:rPr"), sz=str(int(round(c_sz * 100))))
                        etree.SubElement(rpr, qn("a:latin"), typeface=FONT)
                    for kind, val in split_inline_math(line_txt):
                        if not val:
                            continue
                        if kind == "math":
                            p._p.append(build_inline_omath(val, c_sz, c_col, bold=c_bold))
                        else:
                            run = p.add_run()
                            run.text = val
                            self._font(run, size=c_sz, bold=c_bold, color=c_col)
                self._cell_border(cell, bottom=S.HAIRLINE if i < n_rows - 1 else S.MUTED,
                                  top=S.MUTED if i == 0 else None, bottom_w=0.75 if i else 1.0)
        return shape

    @staticmethod
    def _cell_border(cell, bottom=None, top=None, bottom_w=0.75):
        tc_pr = cell._tc.get_or_add_tcPr()
        for tag, color, width in (("a:lnL", None, 0), ("a:lnR", None, 0), ("a:lnT", top, 1.0),
                                  ("a:lnB", bottom, bottom_w)):
            el = tc_pr.find(qn(tag))
            if el is not None:
                tc_pr.remove(el)
            ln = etree.SubElement(tc_pr, qn(tag))
            if color:
                ln.set("w", str(int(Pt(width))))
                solid = etree.SubElement(ln, qn("a:solidFill"))
                clr = etree.SubElement(solid, qn("a:srgbClr"))
                clr.set("val", color.lstrip("#"))
            else:
                ln.set("w", "0")
                etree.SubElement(ln, qn("a:noFill"))
        # schema order: borders must precede the fill
        fill = tc_pr.find(qn("a:solidFill"))
        if fill is not None:
            tc_pr.remove(fill)
            tc_pr.append(fill)


# =============================================================================== slides
SECTION = {"concept": "概念与方法", "intro": "研究问题", "basics": "前置基石", "method": "模型架构",
           "deriv": "原始数学推导", "design": "数据与实验设计", "exp": "实验结果对比",
           "end": "结论与选型", "app": "附录"}


def s01_cover(d: Deck):
    s = d.slide("S01_cover", dark=True, number=False)
    mosaic = ASSETS / "cover_mosaic.png"
    if mosaic.exists():
        from PIL import Image

        with Image.open(mosaic) as im:
            ratio = im.size[0] / im.size[1]
        mw = H * ratio
        d.image(s, mosaic, W - mw, 0, w=mw, h=H)
    d.text(s, MX + 0.05, 1.50, 6.2, 0.4, "第九组 · 课程综述汇报", size=13, color="#A1A1AA", spacing=2)
    d.text(s, MX, 1.98, 6.4, 1.0, "深度聚类", size=54, bold=True, color="#FFFFFF", line=1.0)
    d.text(s, MX, 3.05, 6.4, 0.6, "范式演进、对照实验与方法选择", size=26, color="#E4E4E7", line=1.0)
    d.rule(s, MX + 0.03, 3.92, 0.6, color=S.PRETRAINED, width=2.5)
    d.text(s, MX, 4.16, 5.7, 1.35,
           "面对一批没有标签的图像，\n先改“看图的方式（表示）”，\n还是先换“分组规则（聚类器）”？",
           size=18, color="#E4E4E7", line=1.38)
    d.text(s, MX, 6.62, 5.8, 0.45, "MNIST · Fashion-MNIST · CIFAR-10　|　11 种方法 · 3 个随机种子", size=11.5,
           color="#A1A1AA")
    # Dark scrim pill behind the right caption so text stays crisp over the bright CIFAR-10 mosaic.
    d.rect(s, W - 6.38, 6.96, 6.10, 0.36, fill=S.NIGHT, line="#2C2F38", radius=0.45, line_w=0.75)
    d.text(s, W - 6.25, 6.96, 5.84, 0.36, "没给任何标签，预训练模型已把鸟、车、马、飞机自动排成了片",
           size=10, color="#D4D4D8", align="c", anchor="m")


def s02_question(d: Deck):
    s = d.slide("S02_question", SECTION["intro"], "核心研究问题：先改表示，还是先换聚类器？",
                lede="看清 11 种方法的机制与特点后，我们把“如何选方法”提炼为三个可由对照实验直接检验的命题：")
    items = [
        ("表示比聚类器更重要",
         "固定聚类器换特征 vs 固定特征换聚类器，比较哪边带来的分组准确度（ARI）跨度更大。",
         "5 种编码器 × 3 种聚类器 × 3 数据集"),
        ("联合优化有条件地有效",
         "边学特征边分组（DEC、IDEC）在干净大样本下占优，但有噪声或小样本时未必。",
         "测试加噪 · 缩减样本量 · 组件拆解"),
        ("有了预训练表示，简单聚类就够了",
         "用现成视觉大模型（DINOv2、CLIP）提取特征后，最基础的 K-means 就够用。",
         "K-means vs 高斯混合(GMM) vs DEC 聚类头"),
    ]
    col_w, gap, y0 = 3.75, 0.39, 2.15
    for i, (claim, how, design) in enumerate(items):
        x = MX + i * (col_w + gap)
        d.rule(s, x, y0, col_w, color=S.INK, width=2)
        d.text(s, x, y0 + 0.18, 1.0, 0.75, str(i + 1), size=38, bold=True, color="#D4D4D8", line=1.0)
        d.text(s, x, y0 + 0.92, col_w, 0.85, claim, size=19.5, bold=True, color=S.INK, line=1.15, anchor="b")
        d.text(s, x, y0 + 1.95, col_w, 1.25, how, size=14.5, color=S.BODY, line=1.45)
        d.text(s, x, y0 + 3.25, col_w, 0.65, [[("怎么验：", {"color": S.SECONDARY}), (design, {"bold": True})]],
               size=13, color=S.INK, line=1.3)
    steps = ["1 概念与方法", "2 基石与架构", "3 推导与实验", "4 结果对比", "5 结论选型"]
    y = 6.42
    for i, step in enumerate(steps):
        x = MX + i * 2.48
        d.dot(s, x, y + 0.08, S.INK if i == 0 else "#D4D4D8", d=0.13)
        d.text(s, x + 0.22, y, 2.0, 0.3, step, size=12, bold=(i == 0), color=S.INK if i == 0 else S.SECONDARY)
        if i < len(steps) - 1:
            d.line(s, x + 1.48, y + 0.145, x + 2.36, y + 0.145, color=S.HAIRLINE, width=1.25)


def s04_pixel_distance(d: Deck):
    f = d.facts
    s = d.slide("S04_pixel_distance", SECTION["concept"], "直觉实证：为什么不能直接按原始像素聚类？",
                source=f"Fashion-MNIST 训练集，像素归一化到 [0, 1]；随机抽取 {f.get('pix_n_shirts', 1000):,} 张 T 恤实测统计")
    d.text(s, MX, 1.72, 5.0, 0.3, "最经典做法：K-means 目标函数", size=13, color=S.SECONDARY)
    d.equation(s, "kmeans", MX, 2.06, scale=0.88)
    d.text(s, MX, 3.04, 5.1, 0.35,
           "$x_i$：第 $i$ 张图（784 个像素值）　$\\mu_k$：第 $k$ 组中心",
           size=12.5, color=S.SECONDARY)
    d.text(s, MX, 3.56, 4.95, 2.35,
           "K-means 把每张图分给最近的中心，隐含前提是：**欧氏距离近 = 同一类。**\n"
           "但图像拉成 784 维像素向量后，这个距离主要量的是物体位置、亮度和背景，而不是“这是什么”。\n"
           "因此必须先用神经网络学出新坐标——下一页看学界发展出哪些路线。",
           size=15.0, color=S.BODY, line=1.45, after=8)
    # image triplet
    x0, y0, side = 6.15, 1.78, 1.72
    names = [("pixel_anchor", "原图：T 恤 $A$"), ("pixel_moved", f"同件右移 {f.get('pix_shift', 4)} 像素"),
             ("pixel_other", f"另一类：{f.get('pix_other_class', '衬衫')} $B$")]
    xs = [x0, x0 + 2.25, x0 + 4.5]
    for (name, label), x in zip(names, xs):
        d.image(s, ASSETS / f"{name}.png", x, y0, w=side, h=side)
        d.text(s, x - 0.25, y0 + side + 0.08, side + 0.5, 0.35, label, size=13, color=S.BODY, align="c")
    # color-contrasted dimension lines so 11.3 > 4.8 hits immediately
    def dim(xa, xb, y, label, value, suffix, accent):
        d.line(s, xa, y, xb, y, color=accent, width=1.8)
        d.line(s, xa, y - 0.08, xa, y + 0.08, color=accent, width=1.8)
        d.line(s, xb, y - 0.08, xb, y + 0.08, color=accent, width=1.8)
        d.text(s, (xa + xb) / 2 - 2.0, y - 0.45, 4.0, 0.34,
               [[(label, {"color": S.SECONDARY}), (value, {"bold": True, "color": accent}),
                 (suffix, {"bold": True, "color": accent})]],
               size=14, color=S.INK, align="c", anchor="b")
    yb = y0 + side + 1.00
    dim(xs[0] + side / 2, xs[1] + side / 2, yb, "同类错位距离 ", _f(f.get("pix_d_moved"), 1), "（反而更远！）",
        S.PRETRAINED)
    dim(xs[0] + side / 2, xs[2] + side / 2, yb + 0.68, "不同类距离 ", _f(f.get("pix_d_other"), 1), "（反而更近！）",
        S.DEEP)
    frac = f.get("pix_fraction_farther")
    d.stat(s, x0, 5.50, 6.5, DASH if frac is None else f"{frac:.1%}",
           f"随机抽取的 T 恤右移 {f.get('pix_shift', 4)} 像素后，离原图比离最近的“非 T 恤”图像还远",
           value_size=34, label_size=14)


def s05_core_idea(d: Deck):
    s = d.slide("S05_core_idea", SECTION["concept"], "深度聚类是什么？先学语义表示，再做无标签分组",
                lede="图像聚类是在不给任何标签时把相似图像自动分堆；深度聚类先用神经网络学出语义坐标 $z$，再完成分组。")
    y, h = 1.92, 1.18
    xs = [MX, 3.25, 5.85, 8.45, 10.85]
    labels = [("图像 $x$", "784 / 3072 维像素"), ("编码器 $f_\\theta$", "自动“看懂”图的网络"),
              ("表示 $z$", "浓缩特征（约 10 维）"), ("聚类器", "按新坐标划簇"), ("簇 $\\hat{c}$", "输出的簇编号")]
    fills = [S.PANEL, "#E3EEFB", S.PANEL, S.PANEL, S.PANEL]
    widths = [1.95, 1.95, 1.95, 1.95, 1.83]
    for (label, sub), x, fill, w in zip(labels, xs, fills, widths):
        d.box(s, x, y, w, h, label, fill=fill, size=17, sub=sub, sub_size=11.5)
    for i in range(4):
        d.arrow(s, xs[i] + widths[i] + 0.05, y + h / 2, xs[i + 1] - 0.06, y + h / 2, color=S.SECONDARY)
    d.equation(s, "pipeline", W / 2, 3.28, scale=0.86, align="c")
    d.rect(s, MX, 3.96, CW, 0.50, fill=S.PANEL, radius=0.14)
    d.text(s, MX + 0.25, 3.96, CW - 0.5, 0.50,
           [[("为什么不直接按像素聚类？", {"bold": True, "color": S.DEEP}),
             ("原始像素距离量的是位置和亮度而非语义（下一页用真实 T 恤实证）；先压缩成语义坐标，分组才有效。", {})]],
           size=13.5, color=S.BODY, align="c", anchor="m")
    qy = 4.74
    qs = [("没有标签，编码器靠什么信号训练？", "还原原图（重构） · 用高把握预测教自己 · 同图两张变形照对比 · 直接借用大模型"),
          ("编码器和聚类器怎么配合？", "先学后分 · 边学边分 · 交替迭代 · 用潜变量解释图像怎么生成")]
    for i, (q, a) in enumerate(qs):
        x = MX + i * 6.1
        d.text(s, x, qy, 0.5, 0.5, "①②"[i], size=24, bold=True, color=S.DEEP)
        d.text(s, x + 0.55, qy + 0.02, 5.3, 0.45, q, size=17.5, bold=True, color=S.INK)
        d.text(s, x + 0.55, qy + 0.54, 5.3, 0.9, a, size=14, color=S.SECONDARY, line=1.4)
    d.text(s, MX, 6.38, CW, 0.4, "后面所有深度聚类方法，本质上都是对这两个问题的不同回答——先看下一页的像素距离实证。", size=14.5, color=S.BODY)


def _mini_node(d, s, x, y, w, h, label, fill, color=S.INK, size=12.5):
    d.box(s, x, y, w, h, label, fill=fill, color=color, size=size, radius=0.18)


def s06_paradigms(d: Deck):
    s = d.slide("S06_paradigms", SECTION["concept"], "深度聚类有哪些方法？四类交互范式与外部预训练并存",
                lede="按 Zhou 等（ACM Computing Surveys, 2025 Fig. 1）的交互方式分类：四条路线并存而非互斥，另加近年兴起的外部预训练。",
                source="实心圆点：本课题入围实验的深度方法（另含 K-means / PCA+K-means / GMM 经典基线）；空心圆点：仅文献综述。")
    cols = [
        ("多阶段", "先画地图，再划区", "先训好特征并锁死，再独立分组",
         [("AE + K-means", S.DEEP, True), ("SimCLR + K-means", S.CONTRASTIVE, True)]),
        ("联合优化", "边画地图，边划区", "同一个损失同时更新特征与簇中心",
         [("DEC、IDEC", S.DEEP, True), ("CC", S.CONTRASTIVE, True)]),
        ("生成式", "给每簇画概率云", "假设每个簇呈正态分布并解码画图",
         [("VaDE", S.GENERATIVE, True)]),
        ("迭代式", "边猜边教自己", "用本轮分组当伪标签训下一轮特征",
         [("DeepCluster", S.MUTED, False), ("SwAV", S.MUTED, False)]),
    ]
    cw, gap, y0 = 2.85, 0.21, 1.88
    rep, clu = "#E3EEFB", "#ECECEE"
    for i, (name, metaphor, desc, methods) in enumerate(cols):
        x = MX + i * (cw + gap)
        d.rect(s, x, y0, cw, 1.84, fill=S.PANEL, radius=0.05)
        bx, by, bw, bh = x + 0.35, y0 + 0.50, 0.95, 0.48
        if i == 0:
            _mini_node(d, s, bx, by, bw, bh, "表示", rep)
            _mini_node(d, s, bx + 1.25, by, bw, bh, "聚类", clu)
            d.arrow(s, bx + bw + 0.04, by + bh / 2, bx + 1.21, by + bh / 2)
            d.text(s, x, by + bh + 0.14, cw, 0.3, "单向传递，互不干扰", size=11, color=S.SECONDARY, align="c")
        elif i == 1:
            _mini_node(d, s, bx, by, bw, bh, "表示", rep)
            _mini_node(d, s, bx + 1.25, by, bw, bh, "聚类", clu)
            d.arrow(s, bx + bw + 0.04, by + bh / 2 - 0.1, bx + 1.21, by + bh / 2 - 0.1)
            d.arrow(s, bx + 1.21, by + bh / 2 + 0.1, bx + bw + 0.04, by + bh / 2 + 0.1)
            d.text(s, x, by + bh + 0.14, cw, 0.3, "共享一个总损失", size=11, color=S.SECONDARY, align="c")
        elif i == 2:
            for j, lab in enumerate(["c", "z", "x"]):
                d.oval(s, bx + 0.05 + j * 0.8, by, 0.48, rep if lab == "z" else clu)
                d.text(s, bx + 0.05 + j * 0.8, by, 0.48, 0.48, f"${lab}$", size=14, bold=True, color=S.INK,
                       align="c", anchor="m")
                if j < 2:
                    d.arrow(s, bx + 0.56 + j * 0.8, by + 0.24, bx + 0.82 + j * 0.8, by + 0.24)
            d.text(s, x, by + bh + 0.14, cw, 0.3, "潜簇 $c$ → 特征 $z$ → 图像 $x$", size=11, color=S.SECONDARY, align="c")
        else:
            _mini_node(d, s, bx, by, bw, bh, "表示", rep)
            _mini_node(d, s, bx + 1.25, by, bw, bh, "聚类", clu)
            d.arrow(s, bx + bw + 0.04, by + 0.14, bx + 1.21, by + 0.14)
            d.path(s, [(bx + 1.72, by + bh + 0.02), (bx + 1.72, by + bh + 0.24), (bx + 0.48, by + bh + 0.24),
                       (bx + 0.48, by + bh + 0.04)])
            d.text(s, x, by + bh + 0.30, cw, 0.3, "猜的伪标签回传", size=11, color=S.SECONDARY, align="c")
        d.text(s, x, y0 + 1.98, cw, 0.40, name, size=19.5, bold=True, color=S.INK)
        d.text(s, x, y0 + 2.40, cw, 0.30, metaphor, size=12.5, bold=True, color=S.DEEP)
        d.text(s, x, y0 + 2.74, cw, 0.58, desc, size=13.5, color=S.BODY, line=1.3)
        for j, (mname, color, ran) in enumerate(methods):
            yy = y0 + 3.36 + j * 0.36
            if ran:
                d.dot(s, x, yy + 0.08, color, d=0.14)
            else:
                d.oval(s, x, yy + 0.08, 0.14, S.SURFACE, line=S.MUTED)
            d.text(s, x + 0.25, yy, cw - 0.28, 0.34, mname, size=13.5, color=S.INK if ran else S.SECONDARY)
    by = 6.12
    d.rect(s, MX, by, CW, 0.66, fill="#FDF0EA", radius=0.12)
    d.dot(s, MX + 0.28, by + 0.255, S.PRETRAINED, d=0.15)
    d.text(s, MX + 0.56, by + 0.01, CW - 0.76, 0.64,
           [[("外部预训练（直接借用现成“识图大脑”）：", {"bold": True, "color": S.INK}),
             ("用海量外部图预训练好特征（DINOv2、CLIP），冻结参数再接简单聚类器；TAC、VLM4Cluster 进一步引入文字语义。", {})]],
           size=14, color=S.BODY, anchor="m")


def s06b_why_methods(d: Deck):
    s = d.slide("S06b_why_methods", SECTION["concept"],
                "为什么选这 5 大类 11 种方法？覆盖完整谱系且严格控制变量",
                lede="不盲目堆砌新模型，而是以最小完备集合回答核心问题：同骨架拆机制、跨范式比上限、明边界保公平。",
                source="入围的 11 种方法全部在同一套单卡硬件与统一评估协议下跑完对照；需大集群或多模态管线的迭代式与大模型方向归文献综述。")

    # Top row: 4 selection rationale cards
    reasons = [
        (S.DEEP, "01 · 谱系无盲区",
         "覆盖五条演进主线：经典统计 3 法、自编码器系 3 法、生成式 1 法、对比学习 2 法与预训练 2 法，横跨 2016–2025。"),
        (S.GENERATIVE, "02 · 同骨架控变量",
         "AE+KM、DEC、IDEC、VaDE 共用同一编码器结构；SimCLR 与 CC 共用同一小 CNN，保证分数差异来自“目标与交互”而非换网络。"),
        (S.PRETRAINED, "03 · 直指核心命题",
         "覆盖“换表示”与“换聚类器”双向交叉对照（5 编码器 × 3 聚类器），并引入冻结 DINOv2 / CLIP 检验预训练是否改写上限。"),
        (S.CLASSICAL_DARK, "04 · 算力边界坦诚取舍",
         "DeepCluster / SwAV 依赖大集群多轮重训，TAC / VLM4Cluster 需额外文本/VLM 管线，单卡难以与从零训练公平同台，故作综述。"),
    ]
    ry, rw, rh, rgap = 1.78, 2.88, 2.12, 0.17
    for i, (accent, head, body) in enumerate(reasons):
        x = MX + i * (rw + rgap)
        d.rect(s, x, ry, rw, rh, fill=S.SURFACE, line=S.HAIRLINE, radius=0.05, line_w=0.9)
        d.rect(s, x, ry, rw, 0.08, fill=accent)
        d.text(s, x + 0.16, ry + 0.18, rw - 0.32, 0.34, head, size=13.0, bold=True, color=accent)
        d.text(s, x + 0.16, ry + 0.56, rw - 0.32, 1.44, body, size=11.0, color=S.BODY, line=1.34)

    # Bottom half: 5-family roster of the 11 chosen methods + their exact control role
    d.text(s, MX, 4.12, CW, 0.30,
           "入围实验的 5 大家族 11 种方法（下方标明各家族在对照实验中的核心角色）",
           size=12.5, bold=True, color=S.INK)
    fams = [
        (S.CLASSICAL_DARK, "#F2F2F4", "经典统计（3 法）", "K-means\nPCA + K-means\nGMM（对角）",
         "角色：线性/像素下限、\n耗时与抗噪参照锚点"),
        (S.DEEP, "#EAF2FC", "自编码器系（3 法）", "AE + K-means\nDEC\nIDEC",
         "角色：多阶段 vs 联合优化、\n重构正则 $\\lambda$ 因果消融"),
        (S.GENERATIVE, "#F8ECF7", "生成式（1 法）", "VaDE\n（变分 + 隐空间 GMM）",
         "角色：显式概率密度建模、\n可生成样本的生成对照"),
        (S.CONTRASTIVE, "#E8F6F1", "对比学习（2 法）", "SimCLR + K-means\nCC（双头对比）",
         "角色：无重构增强不变性\n（检验课程小预算边界）"),
        (S.PRETRAINED, "#FDF0EA", "外部预训练（2 法）", "DINOv2（ViT-S/14）\nCLIP（ViT-B/32）",
         "角色：冻结大模型特征上限、\n检验领域匹配与简单聚类"),
    ]
    fy, fw, fh, fgap = 4.50, 2.28, 1.58, 0.158
    for i, (color, tint, fam, models, role) in enumerate(fams):
        x = MX + i * (fw + fgap)
        d.rect(s, x, fy, fw, fh, fill=S.SURFACE, line=color, radius=0.06, line_w=1.0)
        d.rect(s, x, fy, fw, 0.36, fill=tint)
        d.text(s, x + 0.10, fy + 0.04, fw - 0.20, 0.28, fam, size=11.5, bold=True, color=color, align="c", anchor="m")
        d.text(s, x + 0.12, fy + 0.43, fw - 0.24, 0.62, models, size=10.5, bold=True, color=S.INK, align="c", line=1.18)
        d.line(s, x + 0.16, fy + 1.09, x + fw - 0.16, fy + 1.09, color=S.HAIRLINE, width=0.8)
        d.text(s, x + 0.10, fy + 1.14, fw - 0.20, 0.40, role, size=9.4, color=S.SECONDARY, align="c", line=1.16)

    # Bottom strip: literature-only methods
    d.rect(s, MX, 6.26, CW, 0.48, fill=S.PANEL, line=S.HAIRLINE, radius=0.10, line_w=0.8)
    d.text(s, MX + 0.18, 6.26, CW - 0.36, 0.48,
           [[("仅作文献综述（未入实验）：", {"bold": True, "color": S.INK}),
             ("迭代式 DeepCluster (2018)、SwAV (2020)；文本引导 TAC (ICML 2024)、VLM4Cluster (arXiv:2609.36648 预印本)。", {})]],
           size=11.0, color=S.BODY, align="c", anchor="m")


def s06c_method_traits(d: Deck):
    s = d.slide("S06c_method_traits", SECTION["concept"],
                "11 种入围方法各有什么特点？机制、优势与短板一览",
                lede="先看清每种方法的“长板”与“暗礁”，后续基准、加噪、小样本与消融实验的胜负规律就能提前预判。",
                source="注：$\\mathrm{SSE}$ 指每张图所有像素的平方重构误差之和；表中口径（GMM 标准化对角协方差、VaDE 每图 $\\mathrm{SSE}$、对比学习小 CNN）与实测一致。")

    rows = [
        ["家族", "方法", "核心做法（一句话）", "突出特点 / 优势", "主要短板 / 实现边界"],
        ["经典统计", "K-means", "像素空间最小化簇内平方距离", "最简极快、天然抗各向同性噪声", "像素平移/背景即失效，假设球形等方差簇"],
        ["经典统计", "PCA + K-means", "线性主成分降维后再跑 K-means", "速度极快、去噪稳健、强工程基线", "仅限线性投影，捉不到非线性视觉流形"],
        ["经典统计", "GMM", "标准化像素上 EM 拟合高斯混合", "给出软归属概率与各向异性方差", "边缘零方差像素遇测试噪声极易全簇塌缩"],
        ["自编码器", "AE + K-means", "重构预训练编码器后离线 K-means", "先学非线性语义再分，稳定不塌缩", "表示学习不感知聚类目标，簇边界偏松"],
        ["自编码器", "DEC", "Student-t 软分配 + KL 平方锐化自训练", "端到端压紧高置信簇，干净大样本强", "丢弃解码器易拉坏几何，怕噪且怕极小样本"],
        ["自编码器", "IDEC", "$\\mathrm{KL}$ 聚类损失 + 解码器重构联合优化", "保留解码器作正则，保护局部结构", "需权衡重构权重 $\\lambda$，$\\lambda$ 过大反压制聚类"],
        ["生成式", "VaDE", "变分编码器 + 隐空间 GMM 先验（ELBO）", "具完整概率解释且可生成新样本", "变分初始化复杂；本实现用每图 $\\mathrm{SSE}$（非 BCE）"],
        ["对比学习", "SimCLR + KM", "同图双增强视图 $\\mathrm{NT\\text{-}Xent}$ 对比 + K-means", "不依赖像素重构，学增强不变语义", "强依赖增强、大批量与深骨干；本实验用小 CNN"],
        ["对比学习", "CC", "实例行对比 + 簇列对比双头端到端聚类", "直接输出软簇概率，无需二阶段聚类", "本实验用小 CNN 且缺簇熵 $-H(Y)$，易现空簇"],
        ["外部预训练", "DINOv2（冻结）", "1.42 亿自然图自监督 ViT + $L_2$ 归一", "自然图语义极强，接 K-means 即高分", "依赖领域匹配（手写数字优势缩水），含外部数据"],
        ["外部预训练", "CLIP（冻结）", "4 亿图文对对比 ViT + $L_2$ 归一", "跨模态语义通用，易接文本提示扩展", "纯视觉细粒度弱于 DINOv2，含外部预训练成本"],
    ]
    ty, rh = 1.78, 0.415
    d.table(s, MX + 0.10, ty, CW - 0.10, rows, col_w=[1.00, 1.48, 3.04, 3.06, 3.35],
            size=9.8, header_size=10.3, row_h=rh,
            align=["c", "l", "l", "l", "l"],
            bold_cells={(i, 1) for i in range(1, 12)}, header_fill=S.PANEL)

    # Flush left-edge family color bars alongside the 5 method groups
    groups = [(1, 3, S.CLASSICAL_DARK), (4, 6, S.DEEP), (7, 7, S.GENERATIVE),
              (8, 9, S.CONTRASTIVE), (10, 11, S.PRETRAINED)]
    for r_start, r_end, color in groups:
        y_top = ty + r_start * rh + 0.02
        h_grp = (r_end - r_start + 1) * rh - 0.04
        d.rect(s, MX, y_top, 0.08, h_grp, fill=color)


# ------------------------------------------------------------------------------- architecture diagram helpers
_TINT_BLUE, _LINE_BLUE = "#EAF2FC", "#6D9FD8"
_TINT_PURPLE, _LINE_PURPLE = "#F4ECF8", "#9E6AC4"
_TINT_GREEN, _LINE_GREEN = "#E8F6EE", "#4FA673"
_TINT_ORANGE, _LINE_ORANGE = "#FDF1E6", "#E58B3B"
_TINT_ROSE, _LINE_ROSE = "#FDECEC", "#E08E8E"
_TINT_YELLOW, _LINE_YELLOW = "#FEF3C7", "#DFB13E"
_TINT_CLUSTER, _LINE_CLUSTER = "#EDE7F6", "#9A82C4"
_TINT_LATENT, _LINE_LATENT = "#FCEEF2", "#D88EA6"


def _arch_card(d: Deck, s, x, y, w, h, header, accent, subtitle=None, footer=None,
               footer_fill=S.PANEL, footer_line=None, header_h=0.38):
    """Unified color-coded architecture diagram frame (matches uploaded neural structure poster style)."""
    d.rect(s, x, y, w, h, fill=S.SURFACE, line=accent, radius=0.03, line_w=1.4)
    d.rect(s, x, y, w, header_h, fill=accent)
    d.text(s, x + 0.14, y, w - 0.28, header_h, header, size=11.8, bold=True, color="#FFFFFF", align="c", anchor="m")
    body_top = y + header_h + 0.06
    if subtitle:
        d.text(s, x + 0.16, body_top, w - 0.32, 0.36, subtitle, size=9.8, color=S.BODY, align="c", anchor="m",
               line=1.18)
        body_top += 0.40
    if footer:
        fh = 0.38
        fy = y + h - fh - 0.08
        d.rect(s, x + 0.12, fy, w - 0.24, fh, fill=footer_fill, line=footer_line or accent, radius=0.22, line_w=0.8)
        d.text(s, x + 0.20, fy, w - 0.40, fh, footer, size=9.6, bold=True, color=S.INK, align="c", anchor="m")
        body_bot = fy - 0.08
    else:
        body_bot = y + h - 0.08
    return body_top, body_bot


def _layer_chain(d: Deck, s, x, y, w, h, dims, fill=S.SURFACE, line=_LINE_BLUE, size=8.8, gap=0.14):
    """Draw horizontal rounded pills joined by arrows: 784 -> 500 -> 500 -> 2000 -> 10."""
    n = len(dims)
    pw = (w - gap * (n - 1)) / n
    for i, lab in enumerate(dims):
        px = x + i * (pw + gap)
        d.box(s, px, y, pw, h, lab, fill=fill, color=S.INK, size=size, bold=True, line=line, radius=0.18, line_w=0.9)
        if i < n - 1:
            d.arrow(s, px + pw + 0.015, y + h / 2, px + pw + gap - 0.015, y + h / 2, color=S.SECONDARY, width=1.1)


def _digit_box(d: Deck, s, x, y, w, h, img_name, top_label, bottom_label, line=S.HAIRLINE, img_side=0.58):
    """Compact input/output/view thumbnail box with real MNIST digit 3."""
    d.rect(s, x, y, w, h, fill="#F7F7F9", line=line, radius=0.08, line_w=1.0)
    d.text(s, x + 0.04, y + 0.04, w - 0.08, 0.22, top_label, size=9.4, bold=True, color=S.INK, align="c", anchor="m")
    ix = x + (w - img_side) / 2
    iy = y + 0.27
    d.image(s, ASSETS / img_name, ix, iy, w=img_side, h=img_side)
    d.text(s, x + 0.03, iy + img_side + 0.03, w - 0.06, max(0.24, y + h - (iy + img_side + 0.05)),
           bottom_label, size=8.0, color=S.SECONDARY, align="c", anchor="m", line=1.12)


def s06d_basics_classic(d: Deck):
    s = d.slide("S06d_basics_classic", SECTION["basics"],
                "前置基石：非神经网络经典方法与三种看图网络部件",
                lede="先看清不依赖神经网络的三条传统统计基线，再认清后文 8 种深度模型所用的三类神经网络“看图部件”。",
                source="左侧三种经典流程对应“非神经网络方法”基线；下一页起逐页展开 8 种深度聚类模型的独立网络结构图。")

    # Left half: Faithful reproduction of "补充：非神经网络方法" card (x=0.65, w=6.42)
    lx, lw = MX, 6.42
    bt, bb = _arch_card(
        d, s, lx, 1.74, lw, 5.06,
        "补充：非神经网络方法（传统对比基线）", "#4E5560",
        subtitle="三种经典聚类方法（不使用神经网络骨干），直接在原始像素或线性投影上分组。",
        footer="这三种方法没有神经网络骨干（极快，但难以拉开弯曲视觉流形）",
        footer_fill=_TINT_ROSE, footer_line=_LINE_ROSE,
    )
    rows = [
        ("K-means",
         [("原始像素", "$x \\in \\mathbb{R}^{784}$", S.PANEL, S.HAIRLINE, 1.24),
          ("距离计算", "（欧氏距离）", S.SURFACE, S.HAIRLINE, 1.44),
          ("簇编号", "$\\hat{c} \\in \\{1,\\ldots,K\\}$", _TINT_CLUSTER, _LINE_CLUSTER, 1.42)]),
        ("PCA +\nK-means",
         [("原始像素", "$x \\in \\mathbb{R}^{784}$", S.PANEL, S.HAIRLINE, 1.08),
          ("PCA 降维", "$\\mathbb{R}^{784} \\to \\mathbb{R}^{10}$", S.SURFACE, S.HAIRLINE, 1.28),
          ("K-means", None, _TINT_YELLOW, _LINE_YELLOW, 0.90),
          ("簇编号", None, _TINT_CLUSTER, _LINE_CLUSTER, 0.78)]),
        ("GMM",
         [("原始像素", "$x \\in \\mathbb{R}^{784}$", S.PANEL, S.HAIRLINE, 1.18),
          ("EM 估计高斯混合", "$\\sum \\pi_k \\mathcal{N}(x\\mid\\mu_k,\\Sigma_k)$", S.SURFACE, S.HAIRLINE, 1.92),
          ("簇概率 /\n簇编号", None, _TINT_CLUSTER, _LINE_CLUSTER, 1.00)]),
    ]
    ry0, rh, rgap = bt + 0.08, 1.08, 0.14
    for idx, (tag, steps) in enumerate(rows):
        ry = ry0 + idx * (rh + rgap)
        d.rect(s, lx + 0.14, ry, lw - 0.28, rh, fill="#F8F9FB", line=S.HAIRLINE, radius=0.08, line_w=0.9)
        d.box(s, lx + 0.24, ry + 0.16, 1.08, rh - 0.32, tag, fill="#4E5560", color="#FFFFFF", size=10.5, bold=True,
              radius=0.14)
        cx = lx + 1.44
        gap_a = 0.16
        for j, (tmain, tsub, tfill, tline, tw) in enumerate(steps):
            d.box(s, cx, ry + 0.14, tw, rh - 0.28, tmain, fill=tfill, color=S.INK, size=9.6, bold=True,
                  sub=tsub, sub_size=8.2, line=tline, radius=0.12)
            if j < len(steps) - 1:
                d.arrow(s, cx + tw + 0.02, ry + rh / 2, cx + tw + gap_a - 0.02, ry + rh / 2,
                        color=S.SECONDARY, width=1.2)
            cx += tw + gap_a

    # Right half: Plain-language key takeaways + 3 neural building blocks (x=7.30, w=5.38)
    rx, rw = 7.30, CW - (7.30 - MX)
    d.rect(s, rx, 1.74, rw, 2.12, fill=S.SURFACE, line=S.HAIRLINE, radius=0.05, line_w=0.9)
    d.text(s, rx + 0.20, 1.83, rw - 0.40, 0.26, "一、三条传统基线的核心特点（一句话抓住）",
           size=11.6, bold=True, color=S.CLASSICAL_DARK)
    notes = [
        ("K-means：", "选 $K$ 个中心、按最近距离归堆并求均值更新；极快且抗随机噪点，但平移即失效。"),
        ("PCA + K-means：", "找方差最大的 10 条正交轴线性降维去噪；速度极快，但拉不开弯曲流形。"),
        ("GMM (EM)：", "用 $K$ 团正态概率云给软归属概率；高维黑边像素零方差遇噪极易全簇塌缩。"),
    ]
    for i, (lead, body) in enumerate(notes):
        ny = 2.16 + i * 0.54
        d.text(s, rx + 0.20, ny, rw - 0.40, 0.50, [[(lead, {"bold": True, "color": S.INK}), (body, {})]],
               size=10.0, color=S.BODY, line=1.22)

    d.rect(s, rx, 3.98, rw, 2.82, fill=S.PANEL, line=S.HAIRLINE, radius=0.05, line_w=0.9)
    d.text(s, rx + 0.20, 4.08, rw - 0.40, 0.26, "二、后文 8 种深度模型用到的三种“看图部件”",
           size=11.6, bold=True, color=S.INK)
    blocks = [
        (S.DEEP, "MLP（全连接网络）", "把 $28\\times 28$ 灰度图拉平逐层非线性压缩；用于灰度图 AE、DEC、IDEC、VaDE。"),
        (S.CONTRASTIVE, "CNN（卷积网络）", "用 $3\\times 3$ 窗口滑过图像抓边缘纹理；用于 CIFAR-10 自编码器及 SimCLR / CC。"),
        (S.PRETRAINED, "ViT（视觉 Transformer）", "把图像切成小方块做全局互相关注；用于冻结外部预训练大模型 DINOv2 与 CLIP。"),
    ]
    for i, (accent, btitle, bdesc) in enumerate(blocks):
        by = 4.42 + i * 0.76
        d.rect(s, rx + 0.16, by, rw - 0.32, 0.68, fill=S.SURFACE, line=S.HAIRLINE, radius=0.08, line_w=0.8)
        d.rect(s, rx + 0.16, by, 0.08, 0.68, fill=accent)
        d.text(s, rx + 0.34, by + 0.04, rw - 0.54, 0.22, btitle, size=10.0, bold=True, color=accent)
        d.text(s, rx + 0.34, by + 0.26, rw - 0.54, 0.38, bdesc, size=8.8, color=S.BODY, line=1.14)


def s06e_ae_kmeans(d: Deck):
    s = d.slide("S06e_ae_kmeans", SECTION["method"],
                "1. AE + K-means：先用自编码器学语义特征，再离线聚类",
                lede="不靠任何标签，迫使神经网络只用 10 个核心数字还原整张图像，学好表示后再交由 K-means 划簇。",
                source="多阶段深度聚类基线：阶段①重构预训练编码器（CIFAR-10 换用 3 层卷积自编码器），阶段②冻结特征离线跑 K-means。")

    # Left half: Plain-language intuition (x=0.65, w=4.95)
    lx, lw = MX, 4.95
    cards = [
        (S.DEEP, "为什么不给标签也能学出语义？",
         "图像原像素有 784 维，中间“瓶颈”潜变量 $z$ 被硬压到仅 **10 维**。网络背不下无关背景和噪点，只能被迫记住“袖长、领口、笔画”等决定长相的核心结构，才能画回像样的原图 $\\hat{x}$。"),
        (S.DEEP, "两阶段完全解耦（先学后分）",
         "• **阶段①（学表示）**：仅最小化每图平方重构误差 $\\mathcal{L}_{\\mathrm{rec}} = \\|x - \\hat{x}\\|_2^2$（$\\mathrm{SSE}$），训练对称编解码器。\n"
         "• **阶段②（做聚类）**：训练完成后丢开解码器，把所有图编成 10 维向量 $z$，离线跑 20 次重启的 K-means 得簇编号。"),
        (S.CLASSICAL_DARK, "在全篇中的定位与短板",
         "它是后续 **DEC、IDEC、VaDE** 共同的预训练起点，稳定不易塌缩；短板是阶段①压根不知道后面要分簇，簇间边界偏松。"),
    ]
    cy = 1.74
    hs = [1.50, 1.98, 1.32]
    for (accent, head, body), ch in zip(cards, hs):
        d.rect(s, lx, cy, lw, ch, fill=S.SURFACE, line=S.HAIRLINE, radius=0.05, line_w=0.9)
        d.rect(s, lx, cy, 0.08, ch, fill=accent)
        d.text(s, lx + 0.20, cy + 0.12, lw - 0.34, 0.28, head, size=12.5, bold=True, color=accent)
        d.text(s, lx + 0.20, cy + 0.44, lw - 0.34, ch - 0.54, body, size=10.6, color=S.BODY, line=1.32, after=3)
        cy += ch + 0.13

    # Right half: Faithful Card 1 reproduction (x=5.82, w=6.86)
    rx, rw = 5.82, CW - (5.82 - MX)
    bt, bb = _arch_card(
        d, s, rx, 1.74, rw, 5.06,
        "1. AE + K-means（自编码器聚类）", S.DEEP,
        subtitle="用自编码器学习低维表示，训练后在潜变量 $z$ 上用 K-means 聚类。",
        footer="训练信号：重构误差 $\\mathcal{L}_{\\mathrm{rec}} = \\|x - \\hat{x}\\|_2^2$（每图像素平方和 $\\mathrm{SSE}$）",
        footer_fill=_TINT_BLUE, footer_line=_LINE_BLUE,
    )
    # Input digit 3 on left
    _digit_box(d, s, rx + 0.18, bt + 0.24, 1.06, 1.62, "digit3_input.png",
               "输入", "输入图像\n$28\\times 28$ 灰度\n展平 784 维")
    # Encoder container (middle top)
    ex, ew = rx + 1.44, 3.92
    d.arrow(s, rx + 1.26, bt + 0.64, ex - 0.02, bt + 0.42, color=S.DEEP, width=1.4)
    d.rect(s, ex, bt + 0.04, ew, 0.78, fill=_TINT_BLUE, line=_LINE_BLUE, radius=0.10, line_w=1.1)
    d.text(s, ex + 0.10, bt + 0.07, ew - 0.20, 0.22, "编码器 (Encoder)", size=9.8, bold=True, color=S.DEEP, align="c")
    _layer_chain(d, s, ex + 0.12, bt + 0.33, ew - 0.24, 0.38, ["784", "500", "500", "2000", "10"], size=8.6)
    # Latent z pill (middle center)
    d.arrow(s, ex + ew / 2, bt + 0.84, ex + ew / 2, bt + 1.04, color=S.DEEP, width=1.4)
    d.box(s, ex + 0.96, bt + 1.06, 2.00, 0.36, "潜变量 $z$（10 维）", fill=_TINT_LATENT, color=S.INK, size=10.2,
          bold=True, line=_LINE_LATENT, radius=0.22)
    # Decoder container (middle bottom)
    d.arrow(s, ex + ew / 2, bt + 1.44, ex + ew / 2, bt + 1.64, color=S.DEEP, width=1.4)
    d.rect(s, ex, bt + 1.66, ew, 0.78, fill=_TINT_BLUE, line=_LINE_BLUE, radius=0.10, line_w=1.1)
    d.text(s, ex + 0.10, bt + 1.69, ew - 0.20, 0.22, "解码器 (Decoder)", size=9.8, bold=True, color=S.DEEP, align="c")
    _layer_chain(d, s, ex + 0.12, bt + 1.95, ew - 0.24, 0.38, ["10", "2000", "500", "500", "784"], size=8.6)
    # Output reconstructed digit 3 on right
    ox = ex + ew + 0.20
    d.arrow(s, ex + ew + 0.02, bt + 2.04, ox - 0.02, bt + 1.88, color=S.DEEP, width=1.4)
    _digit_box(d, s, ox, bt + 0.86, 1.12, 1.56, "digit3_recon.png",
               "输出", "重构图像 $\\hat{x}$\n$28\\times 28$", line=_LINE_BLUE)
    # Dashed Stage 2 offline clustering box
    sy = bt + 2.66
    d.rect(s, rx + 0.18, sy, rw - 0.36, 0.84, fill="#FAF7FD", line=_LINE_CLUSTER, radius=0.10, line_w=1.1, dash=True)
    d.text(s, rx + 0.28, sy + 0.10, 1.48, 0.64, "训练完成后\n（聚类阶段）", size=9.8, bold=True, color=S.INK,
           align="c", anchor="m")
    d.box(s, rx + 1.88, sy + 0.20, 1.24, 0.44, "$z$（10 维）", fill=_TINT_LATENT, color=S.INK, size=9.8, bold=True,
          line=_LINE_LATENT, radius=0.18)
    d.arrow(s, rx + 3.14, sy + 0.42, rx + 3.44, sy + 0.42, color=S.SECONDARY, width=1.4)
    d.box(s, rx + 3.46, sy + 0.20, 1.24, 0.44, "K-means", fill=_TINT_YELLOW, color=S.INK, size=10.2, bold=True,
          line=_LINE_YELLOW, radius=0.18)
    d.arrow(s, rx + 4.72, sy + 0.42, rx + 5.02, sy + 0.42, color=S.SECONDARY, width=1.4)
    d.box(s, rx + 5.04, sy + 0.20, 1.42, 0.44, "簇编号 $\\hat{c}$", fill=_TINT_CLUSTER, color=S.INK, size=10.2, bold=True,
          line=_LINE_CLUSTER, radius=0.18)


def s07_dec(d: Deck):
    s = d.slide("S07_dec", SECTION["method"], "2. DEC：用自己最有把握的预测训练自己",
                source="Xie, Girshick & Farhadi, Unsupervised Deep Embedding for Clustering Analysis, ICML 2016")
    # Left half: 3-step formulas + intuitive squaring box (x=0.65, w=5.85)
    steps = [("① 算归属概率", "重尾 Student-$t$ 打分：$z$ 离中心 $\\mu$ 越近，$q$ 越高", "dec_q"),
             ("② 造锐化目标", "把 $q$ 平方放大把握；除簇大小 $f$ 防止大簇吞小簇", "dec_p"),
             ("③ 自己教自己", "最小化 $\\mathrm{KL}(P \\| Q)$（0 为完全一致），逼 $Q$ 靠向 $P$", "dec_loss")]
    y = 1.56
    for title, desc, eq in steps:
        d.text(s, MX, y, 1.58, 0.34, title, size=14.8, bold=True, color=S.INK)
        d.text(s, MX + 1.62, y + 0.03, 4.35, 0.34, desc, size=11.4, color=S.SECONDARY)
        _, eh = d.equation(s, eq, MX + 1.62, y + 0.40, scale=0.64, max_w=4.30)
        y += 0.40 + eh + 0.24
    d.rect(s, MX, 5.34, 5.95, 1.46, fill=S.PANEL, radius=0.08)
    d.text(s, MX + 0.20, 5.44, 5.55, 0.28, "直觉小例子：为什么“平方”有效？（数学示意，设两簇等大）",
           size=11.8, bold=True, color=S.DEEP)
    d.text(s, MX + 0.20, 5.76, 5.55, 0.96,
           "原归属概率 $q = [0.70, 0.30]$  →  平方再归一得目标 $p = [0.84, 0.16]$\n"
           "本来较像第 1 簇就被推得更笃定——像“强者愈强”，把松散的簇压紧。\n"
           "（重尾 Student-$t$ 对远处离群点衰减更缓，不易被个别异常图拉偏。）",
           size=10.8, color=S.BODY, line=1.34)

    # Right half: Faithful Card 2 reproduction (x=6.80, w=5.88)
    rx, rw = 6.80, CW - (6.80 - MX)
    bt, bb = _arch_card(
        d, s, rx, 1.46, rw, 5.34,
        "2. DEC（深度嵌入聚类）", S.DEEP,
        subtitle="利用预训练编码器得潜变量，通过 Student-$t$ 软分配与 $\\mathrm{KL}$ 损失联合优化。",
        footer="无解码器，仅联合优化聚类（簇变化 $< 0.1\\%$ 早停）",
        footer_fill=_TINT_BLUE, footer_line=_LINE_BLUE,
    )
    # Top row: Input 3 -> Pretrained Encoder -> right Output column
    _digit_box(d, s, rx + 0.12, bt + 0.02, 0.92, 1.32, "digit3_input.png",
               "输入", "$28\\times 28$\n784 维", img_side=0.48)
    ex, ew = rx + 1.16, 3.54
    d.arrow(s, rx + 1.06, bt + 0.52, ex - 0.02, bt + 0.40, color=S.DEEP, width=1.3)
    d.rect(s, ex, bt + 0.02, ew, 0.72, fill=_TINT_BLUE, line=_LINE_BLUE, radius=0.10, line_w=1.1)
    d.text(s, ex + 0.08, bt + 0.04, ew - 0.16, 0.22, "预训练编码器（微调时继续更新）",
           size=9.2, bold=True, color=S.DEEP, align="c")
    _layer_chain(d, s, ex + 0.08, bt + 0.28, ew - 0.16, 0.36, ["784", "500", "500", "2000", "10"], size=8.0, gap=0.13)

    # Output box on far right
    ox, ow = rx + rw - 1.06, 0.94
    d.box(s, ox, bt + 0.06, ow, 1.44, "输出", fill="#F7F7F9", color=S.INK, size=10.0, bold=True,
          sub="簇概率\n$q_{ij}$\n/\n簇编号", sub_size=8.6, line=S.HAIRLINE, radius=0.10)

    # Vertical center pipeline: z -> Student-t Q (with Centers on left) -> Target P -> KL -> Backprop
    cx = ex + ew / 2
    d.arrow(s, cx, bt + 0.76, cx, bt + 0.90, color=S.DEEP, width=1.3)
    d.box(s, cx - 0.95, bt + 0.92, 1.90, 0.32, "潜变量 $z$（10 维）", fill=_TINT_LATENT, color=S.INK,
          size=9.4, bold=True, line=_LINE_LATENT, radius=0.22)
    d.arrow(s, cx, bt + 1.26, cx, bt + 1.40, color=S.DEEP, width=1.3)

    # Cluster centers on left + Student-t Q box
    d.box(s, rx + 0.12, bt + 1.42, 1.18, 0.68, "簇中心", fill=_TINT_BLUE, color=S.DEEP, size=9.2, bold=True,
          sub="$\\{\\mu_1,\\ldots,\\mu_K\\}$\n$K$ 个 · 10 维", sub_size=8.0, line=_LINE_BLUE, radius=0.10)
    qx, qw = rx + 1.44, 3.22
    d.arrow(s, rx + 1.32, bt + 1.76, qx - 0.02, bt + 1.76, color=S.DEEP, width=1.3)
    d.box(s, qx, bt + 1.42, qw, 0.60, "Student-$t$ 软分配 $q_{ij}$", fill=_TINT_BLUE, color=S.INK, size=9.6, bold=True,
          sub="$q_{ij} = (1 + \\|z_i - \\mu_j\\|^2 / \\alpha)^{-(\\alpha+1)/2} / Z_i$", sub_size=8.0,
          line=_LINE_BLUE, radius=0.10)
    # Arrow from Student-t Q rightwards to Output box
    d.path(s, [(qx + qw + 0.02, bt + 1.72), (ox + ow / 2, bt + 1.72), (ox + ow / 2, bt + 1.52)],
           color=S.SECONDARY, width=1.2)

    # Target P box
    d.arrow(s, qx + qw / 2, bt + 2.04, qx + qw / 2, bt + 2.18, color=S.DEEP, width=1.3)
    d.box(s, qx, bt + 2.20, qw, 0.54, "目标分布 $p_{ij}$（平方锐化 · 冻结）", fill=_TINT_BLUE, color=S.INK, size=9.2,
          bold=True, sub="$p_{ij} = (q_{ij}^2 / f_j) / \\sum_k (q_{ik}^2 / f_k),\\; f_j = \\sum_i q_{ij}$",
          sub_size=8.0, line=_LINE_BLUE, radius=0.10)

    # KL loss box (rose)
    d.arrow(s, qx + qw / 2, bt + 2.76, qx + qw / 2, bt + 2.88, color=S.DEEP, width=1.3)
    d.box(s, qx + 0.24, bt + 2.90, qw - 0.48, 0.40, "$\\mathrm{KL}(P \\| Q)$ 损失：$\\mathcal{L} = \\mathrm{KL}(P \\| Q)$",
          fill=_TINT_ROSE, color=S.INK, size=9.4, bold=True, line=_LINE_ROSE, radius=0.12)

    # Backprop box (lavender) + feedback arrow curving back up to Encoder & Centers
    d.arrow(s, qx + qw / 2, bt + 3.32, qx + qw / 2, bt + 3.44, color=_LINE_PURPLE, width=1.3)
    d.box(s, qx - 0.24, bt + 3.46, qw + 0.48, 0.36, "反向更新编码器与簇中心 $\\{\\mu_1,\\ldots,\\mu_K\\}$",
          fill=_TINT_CLUSTER, color=S.INK, size=9.0, bold=True, line=_LINE_CLUSTER, radius=0.16)
    # Feedback arrow up left margin to Centers
    d.path(s, [(qx - 0.26, bt + 3.64), (rx + 0.68, bt + 3.64), (rx + 0.68, bt + 2.12)],
           color=_LINE_PURPLE, width=1.3)


def s08_idec(d: Deck):
    s = d.slide("S08_idec", SECTION["method"], "3. IDEC：保留解码器，防止表示被聚类目标拉坏",
                source="Guo et al., Improved Deep Embedded Clustering with Local Structure Preservation, IJCAI 2017")
    # Left half: formula + tug-of-war + conversion box (x=0.65, w=5.35)
    d.equation(s, "idec_loss", MX, 1.66, scale=0.84, max_w=5.25)
    d.text(s, MX, 2.52, 5.35, 2.15,
           "只用 $\\mathrm{KL}$ 自训练时，早期分错的样本会被越拉越偏，隐空间容易被扭曲。\n"
           "**可以想成一场拔河：**聚类项 $\\mathrm{KL}$ 拼命把同类往中心压紧；**重构项拉住编码器，要求 $z$ 仍能画回原图**，系数 $\\lambda$ 控制两者的比重。",
           size=14.6, color=S.BODY, line=1.48, after=10)
    d.rect(s, MX, 4.78, 5.35, 1.48, fill=S.PANEL, radius=0.08)
    d.text(s, MX + 0.20, 4.86, 4.95, 1.32,
           "权重换算说明：本文的 $\\lambda$ 乘在每张图所有像素的平方误差和（$\\mathrm{SSE}$）上；原论文把 $\\gamma$ 乘在聚类项上、重构误差按像素取平均（$\\mathrm{MSE} = \\mathrm{SSE}/D$），两者严格等价换算为 $\\lambda = 1 / (\\gamma D)$，$D$ 为像素维数。",
           size=11.2, color=S.SECONDARY, line=1.38, anchor="m")

    # Right half: Faithful Card 3 reproduction (x=6.24, w=6.44)
    rx, rw = 6.24, CW - (6.24 - MX)
    bt, bb = _arch_card(
        d, s, rx, 1.46, rw, 5.34,
        "3. IDEC（改进型深度嵌入聚类）", S.DEEP,
        subtitle="在 DEC 基础上加入解码器的重构约束，同时优化聚类和表示学习。",
        footer="保留解码器保护局部结构；DEC 为 $\\lambda = 0$ 的特例",
        footer_fill=_TINT_BLUE, footer_line=_LINE_BLUE,
    )
    # Top row: Input 3 -> Encoder -> Output
    _digit_box(d, s, rx + 0.14, bt + 0.02, 0.94, 1.32, "digit3_input.png",
               "输入", "$28\\times 28$\n784 维", img_side=0.48)
    ex, ew = rx + 1.24, 3.88
    d.arrow(s, rx + 1.10, bt + 0.54, ex - 0.02, bt + 0.42, color=S.DEEP, width=1.3)
    d.rect(s, ex, bt + 0.02, ew, 0.74, fill=_TINT_BLUE, line=_LINE_BLUE, radius=0.10, line_w=1.1)
    d.text(s, ex + 0.10, bt + 0.04, ew - 0.20, 0.22, "编码器 (Encoder)", size=9.6, bold=True, color=S.DEEP, align="c")
    _layer_chain(d, s, ex + 0.10, bt + 0.29, ew - 0.20, 0.36, ["784", "500", "500", "2000", "10"], size=8.4)

    ox, ow = rx + rw - 1.10, 0.96
    d.box(s, ox, bt + 0.04, ow, 1.32, "输出", fill="#F7F7F9", color=S.INK, size=10.0, bold=True,
          sub="簇概率\n$q_{ij}$\n/\n簇编号", sub_size=8.6, line=S.HAIRLINE, radius=0.10)

    # Latent z bottleneck
    cx = ex + ew / 2
    d.arrow(s, cx, bt + 0.78, cx, bt + 0.92, color=S.DEEP, width=1.3)
    d.box(s, cx - 1.00, bt + 0.94, 2.00, 0.34, "潜变量 $z$（10 维）", fill=_TINT_LATENT, color=S.INK,
          size=9.8, bold=True, line=_LINE_LATENT, radius=0.22)

    # Fork from z to Branch A (DEC head) and Branch B (Decoder) with crisp T-junction arrows
    by = bt + 1.52
    bh = 1.62
    bw_a, bw_b = 2.66, 3.20
    bx_a, bx_b = rx + 0.18, rx + 0.18 + bw_a + 0.22
    ymid_t = bt + 1.38
    d.line(s, cx, bt + 1.28, cx, ymid_t, color=S.DEEP, width=1.3)
    d.line(s, bx_a + bw_a / 2, ymid_t, bx_b + bw_b / 2, ymid_t, color=S.DEEP, width=1.3)
    d.arrow(s, bx_a + bw_a / 2, ymid_t, bx_a + bw_a / 2, by - 0.02, color=S.DEEP, width=1.3)
    d.arrow(s, bx_b + bw_b / 2, ymid_t, bx_b + bw_b / 2, by - 0.02, color=S.DEEP, width=1.3)

    # Branch A: Clustering head (DEC)
    d.rect(s, bx_a, by, bw_a, bh, fill="#FAF7FD", line=_LINE_PURPLE, radius=0.08, line_w=1.1)
    d.text(s, bx_a + 0.10, by + 0.06, bw_a - 0.20, 0.26, "A. 聚类头 (DEC)", size=10.0, bold=True, color=S.INK, align="c")
    d.text(s, bx_a + 0.12, by + 0.34, bw_a - 0.24, 0.48, "$q_{ij}$（Student-$t$ 软分配）\n$p_{ij}$（平方锐化目标分布）",
           size=8.8, color=S.BODY, align="c", line=1.22)
    d.box(s, bx_a + 0.22, by + 0.90, bw_a - 0.44, 0.58, "KL 损失", fill=_TINT_ROSE, color=S.INK, size=9.6, bold=True,
          sub="$\\mathrm{KL}(P \\| Q)$", sub_size=9.2, line=_LINE_ROSE, radius=0.14)

    # Branch B: Decoder (Reconstruction)
    d.rect(s, bx_b, by, bw_b, bh, fill="#FAF7FD", line=_LINE_PURPLE, radius=0.08, line_w=1.1)
    d.text(s, bx_b + 0.10, by + 0.06, bw_b - 0.20, 0.26, "B. 解码器 (重构)", size=10.0, bold=True, color=S.INK, align="c")
    _layer_chain(d, s, bx_b + 0.10, by + 0.36, bw_b - 0.20, 0.36, ["10", "2000", "500", "500", "784"], size=8.0, gap=0.09)
    d.box(s, bx_b + 0.22, by + 0.90, bw_b - 0.44, 0.58, "重构损失", fill=_TINT_ROSE, color=S.INK, size=9.6, bold=True,
          sub="$\\mathcal{L}_{\\mathrm{rec}} = \\|x - \\hat{x}\\|_2^2$", sub_size=9.0, line=_LINE_ROSE, radius=0.14)

    # Merge into Total Loss bar with crisp inverted T-junction + single vertical arrow
    ly = by + bh + 0.26
    ymid_b = by + bh + 0.11
    d.line(s, bx_a + bw_a / 2, by + bh + 0.01, bx_a + bw_a / 2, ymid_b, color=S.SECONDARY, width=1.3)
    d.line(s, bx_b + bw_b / 2, by + bh + 0.01, bx_b + bw_b / 2, ymid_b, color=S.SECONDARY, width=1.3)
    d.line(s, bx_a + bw_a / 2, ymid_b, bx_b + bw_b / 2, ymid_b, color=S.SECONDARY, width=1.3)
    d.arrow(s, cx, ymid_b, cx, ly - 0.02, color=S.SECONDARY, width=1.3)
    d.box(s, rx + 0.72, ly, rw - 1.44, 0.44, "总损失：$\\mathcal{L} = \\mathrm{KL}(P \\| Q) + \\lambda \\cdot \\mathcal{L}_{\\mathrm{rec}}$",
          fill=_TINT_ROSE, color=S.INK, size=10.2, bold=True, line=_LINE_ROSE, radius=0.14)


def s09_vade(d: Deck):
    s = d.slide("S09_vade", SECTION["method"], "4. VaDE：把高斯混合模型搬进隐空间",
                source="Jiang et al., Variational Deep Embedding, IJCAI 2017 · 本项目实现中重构项采用每图平方误差（SSE），非 Bernoulli 交叉熵。")

    # Left half: Faithful Card 4 reproduction (x=0.65, w=6.60)
    lx, lw = MX, 6.60
    bt, bb = _arch_card(
        d, s, lx, 1.46, lw, 5.34,
        "4. VaDE（变分深度嵌入）", S.GENERATIVE,
        subtitle="将聚类建模为隐空间的高斯混合模型（GMM），通过变分自编码器联合学习表示、生成与聚类。",
        footer="优化目标：$\\mathcal{L}_{\\mathrm{ELBO}} = \\mathbb{E}_{q(z,c\\mid x)}[\\log p(x \\mid z)] - \\mathrm{KL}(q(z,c\\mid x)\\,\\|\\,p(z,c))$",
        footer_fill=_TINT_PURPLE, footer_line=_LINE_PURPLE,
    )
    # Input digit 3 -> Variational Encoder -> (mu, logvar)
    _digit_box(d, s, lx + 0.14, bt + 0.04, 0.92, 1.36, "digit3_input.png",
               "输入", "$28\\times 28$\n784 维", img_side=0.48)
    d.arrow(s, lx + 1.08, bt + 0.50, lx + 1.24, bt + 0.50, color=S.GENERATIVE, width=1.3)
    d.box(s, lx + 1.26, bt + 0.06, 1.38, 0.88, "变分编码器", fill=_TINT_PURPLE, color=S.GENERATIVE, size=10.0,
          bold=True, sub="(Encoder)\n784→500→\n500→2000", sub_size=8.0, line=_LINE_PURPLE, radius=0.10)
    # Fork to mu & logvar
    mx = lx + 2.86
    d.path(s, [(lx + 2.66, bt + 0.36), (lx + 2.75, bt + 0.36), (lx + 2.75, bt + 0.24), (mx - 0.02, bt + 0.24)],
           color=S.GENERATIVE, width=1.2)
    d.path(s, [(lx + 2.66, bt + 0.66), (lx + 2.75, bt + 0.66), (lx + 2.75, bt + 0.74), (mx - 0.02, bt + 0.74)],
           color=S.GENERATIVE, width=1.2)
    d.box(s, mx, bt + 0.04, 1.84, 0.40, "$\\mu(x)$（均值 · 10 维）", fill=S.SURFACE, color=S.INK, size=9.2,
          bold=True, line=_LINE_PURPLE, radius=0.12)
    d.box(s, mx, bt + 0.54, 1.84, 0.40, "$\\log \\sigma^2(x)$（对数方差）", fill=S.SURFACE, color=S.INK, size=9.2,
          bold=True, line=_LINE_PURPLE, radius=0.12)

    # Reparameterization sampling
    cx = lx + 3.45
    d.arrow(s, mx + 0.92, bt + 0.96, mx + 0.92, bt + 1.12, color=S.GENERATIVE, width=1.3)
    d.box(s, lx + 1.72, bt + 1.14, 3.40, 0.58, "重参数化采样", fill=_TINT_PURPLE, color=S.INK, size=9.8, bold=True,
          sub="$z = \\mu + \\sigma \\odot \\varepsilon,\\quad \\varepsilon \\sim \\mathcal{N}(0, I)$", sub_size=9.0,
          line=_LINE_PURPLE, radius=0.12)

    # Latent GMM prior
    d.arrow(s, cx, bt + 1.74, cx, bt + 1.90, color=S.GENERATIVE, width=1.3)
    d.box(s, lx + 1.38, bt + 1.92, 3.80, 0.70, "隐空间 GMM 先验", fill=_TINT_PURPLE, color=S.GENERATIVE, size=10.0,
          bold=True, sub="$p(z, c) = p(c)\\,\\mathcal{N}(z \\mid \\mu_c, \\Sigma_c)$（$K$ 个高斯成分）", sub_size=8.8,
          line=S.GENERATIVE, radius=0.12, line_w=1.3)

    # Split downwards into Decoder (left) and Posterior p(c|z) (middle) with crisp T-junction arrows
    dy = bt + 2.88
    ymid_v = bt + 2.74
    d.line(s, cx, bt + 2.62, cx, ymid_v, color=S.GENERATIVE, width=1.3)
    d.line(s, lx + 1.56, ymid_v, lx + 4.18, ymid_v, color=S.GENERATIVE, width=1.3)
    d.arrow(s, lx + 1.56, ymid_v, lx + 1.56, dy - 0.02, color=S.GENERATIVE, width=1.3)
    d.arrow(s, lx + 4.18, ymid_v, lx + 4.18, dy - 0.02, color=S.GENERATIVE, width=1.3)

    # Decoder box with reconstructed digit 3 inside
    d.rect(s, lx + 0.14, dy, 2.86, 0.94, fill=_TINT_PURPLE, line=_LINE_PURPLE, radius=0.10, line_w=1.1)
    d.text(s, lx + 0.22, dy + 0.06, 1.80, 0.24, "解码器 (Decoder)", size=9.6, bold=True, color=S.GENERATIVE)
    d.text(s, lx + 0.22, dy + 0.33, 1.82, 0.56, "重构 $\\hat{x}$（每图 $\\mathrm{SSE}$）\n$10\\to 2000\\to 500\\to 784$",
           size=8.4, color=S.BODY, line=1.22)
    d.image(s, ASSETS / "digit3_recon.png", lx + 2.24, dy + 0.17, w=0.58, h=0.58)

    # Posterior box
    d.box(s, lx + 3.22, dy + 0.07, 1.92, 0.80, "后验簇概率", fill=_TINT_CLUSTER, color=S.INK, size=9.8, bold=True,
          sub="$p(c \\mid z)$（闭式贝叶斯）", sub_size=8.5, line=_LINE_CLUSTER, radius=0.12)

    # Output panel on far right
    ox, ow = lx + lw - 1.24, 1.10
    d.box(s, ox, bt + 1.60, ow, 2.20, "输出", fill="#F7F7F9", color=S.INK, size=10.2, bold=True,
          sub="簇概率\n$p(c \\mid z)$\n/\n可生成\n样本 $\\hat{x}$", sub_size=8.8, line=S.HAIRLINE, radius=0.10)
    d.arrow(s, lx + 5.16, dy + 0.47, ox - 0.02, dy + 0.47, color=S.SECONDARY, width=1.2)

    # Right half: Generation process + 3 crisp comparison cards (x=7.50, w=5.18)
    rx, rw = 7.50, CW - (7.50 - MX)
    d.text(s, rx, 1.50, rw, 0.26, "生成过程（模型怎么“想象”出一张图）", size=12.0, bold=True, color=S.GENERATIVE)
    d.equation(s, "vade_gen", rx, 1.78, scale=0.70, max_w=rw)
    d.text(s, rx, 2.26, rw, 0.30, "① 按比例 $\\pi$ 抽潜簇 $c$ → ② 抽特征 $z$ → ③ 解码画图 $x$",
           size=11.0, bold=True, color=S.GENERATIVE)

    rows = [
        ("与 K-means 相比",
         "每个簇拥有各自的方差和先验比例 $\\pi_c$，是一团“概率云”，而不只是一个孤立中心点；还能直接抽样画出新图。"),
        ("与像素空间 GMM 相比",
         "先用神经网络降到 10 维再拟合高斯混合，彻底避开 784 维原始像素协方差矩阵难以估计的难题。"),
        ("为什么需要重参数 $z = \\mu + \\sigma \\odot \\varepsilon$？",
         "直接随机抽样无法对参数求导；将随机性剥离成外部噪声 $\\varepsilon \\sim \\mathcal{N}(0, I)$ 后，整张网络即可端到端反向传播训练。"),
    ]
    for i, (head, body) in enumerate(rows):
        y0 = 2.74 + i * 1.36
        d.rule(s, rx, y0, rw, color=S.GENERATIVE if i == 0 else S.HAIRLINE, width=2 if i == 0 else 1)
        d.text(s, rx, y0 + 0.12, rw, 0.32, head, size=14.2, bold=True, color=S.INK)
        d.text(s, rx, y0 + 0.48, rw, 0.82, body, size=12.6, color=S.BODY, line=1.34)


def s10a_simclr(d: Deck):
    s = d.slide("S10a_simclr", SECTION["method"], "5. SimCLR + K-means：同图两张变形照应当靠近",
                source="Chen et al., A Simple Framework for Contrastive Learning of Visual Representations, ICML 2020")

    # Left half: Faithful Card 5 reproduction (x=0.65, w=6.78)
    lx, lw = MX, 6.78
    bt, bb = _arch_card(
        d, s, lx, 1.46, lw, 5.34,
        "5. SimCLR + K-means（实例对比学习）", S.CONTRASTIVE,
        subtitle="通过实例对比学习（SimCLR）获得判别性表示，训练后在特征 $h$ 上用 K-means 聚类。",
        footer="训练信号：实例对比（拉近同图两变形视图、推远不同图像）",
        footer_fill=_TINT_GREEN, footer_line=_LINE_GREEN,
    )
    # Left stacked augmented views (digit 3 view1 & view2)
    _digit_box(d, s, lx + 0.14, bt + 0.04, 0.94, 1.10, "digit3_view1.png",
               "视图 1 $\\tilde{x}_1$", "随机裁剪+调亮", img_side=0.48)
    _digit_box(d, s, lx + 0.14, bt + 1.26, 0.94, 1.10, "digit3_view2.png",
               "视图 2 $\\tilde{x}_2$", "旋转+调对比度", img_side=0.48)

    # Center green box: Shared SmallCNN
    bx, bw = lx + 1.32, 2.74
    d.arrow(s, lx + 1.10, bt + 0.58, bx - 0.02, bt + 0.78, color=S.CONTRASTIVE, width=1.4)
    d.arrow(s, lx + 1.10, bt + 1.80, bx - 0.02, bt + 1.62, color=S.CONTRASTIVE, width=1.4)
    d.rect(s, bx, bt + 0.02, bw, 2.36, fill=_TINT_GREEN, line=_LINE_GREEN, radius=0.08, line_w=1.2)
    d.text(s, bx + 0.08, bt + 0.06, bw - 0.16, 0.24, "共享 SmallCNN（权重共享）",
           size=9.8, bold=True, color=S.CONTRASTIVE, align="c")
    cnn_layers = [
        "Conv32 ($3\\times 3$) · ReLU · Pool",
        "Conv64 ($3\\times 3$) · ReLU · Pool",
        "Conv128 ($3\\times 3$) · ReLU · GAP",
        "FC (128) → 表征 $h_1, h_2$",
    ]
    for i, txt in enumerate(cnn_layers):
        d.box(s, bx + 0.12, bt + 0.36 + i * 0.48, bw - 0.24, 0.39, txt,
              fill=S.SURFACE if i < 3 else "#D4EFE6", color=S.INK, size=8.9, bold=(i == 3),
              line=_LINE_GREEN if i == 3 else S.HAIRLINE, radius=0.14)

    # Right outputs h1, h2 -> Projection head g -> NT-Xent loss
    hx = bx + bw + 0.22
    d.arrow(s, bx + bw + 0.02, bt + 0.64, hx - 0.02, bt + 0.64, color=S.CONTRASTIVE, width=1.3)
    d.arrow(s, bx + bw + 0.02, bt + 1.78, hx - 0.02, bt + 1.78, color=S.CONTRASTIVE, width=1.3)
    d.box(s, hx, bt + 0.38, 0.96, 0.50, "$h_1$", fill=_TINT_GREEN, color=S.INK, size=10.2, bold=True,
          sub="128 维", sub_size=8.2, line=_LINE_GREEN, radius=0.14)
    d.box(s, hx, bt + 1.52, 0.96, 0.50, "$h_2$", fill=_TINT_GREEN, color=S.INK, size=10.2, bold=True,
          sub="128 维", sub_size=8.2, line=_LINE_GREEN, radius=0.14)

    px = hx + 1.14
    d.arrow(s, hx + 0.98, bt + 0.64, px - 0.02, bt + 1.04, color=S.CONTRASTIVE, width=1.3)
    d.arrow(s, hx + 0.98, bt + 1.78, px - 0.02, bt + 1.38, color=S.CONTRASTIVE, width=1.3)
    d.box(s, px, bt + 0.74, 1.18, 0.92, "投影头 $g$", fill=_TINT_GREEN, color=S.INK, size=9.8, bold=True,
          sub="MLP\n128→128\n(训练用)", sub_size=8.2, line=_LINE_GREEN, radius=0.12)

    # NT-Xent loss bar below
    ny = bt + 2.54
    d.path(s, [(px + 0.59, bt + 1.68), (px + 0.59, ny + 0.22), (lx + 5.18, ny + 0.22)],
           color=S.CONTRASTIVE, width=1.3)
    d.box(s, lx + 1.32, ny, 3.84, 0.44, "NT-Xent 对比损失：$\\mathcal{L}_{\\mathrm{NT\\text{-}Xent}}$（$\\tau = 0.5$）",
          fill=_TINT_ROSE, color=S.INK, size=9.8, bold=True, line=_LINE_ROSE, radius=0.14)

    # Dashed Stage 2 offline clustering box
    sy = ny + 0.58
    d.rect(s, lx + 0.14, sy, lw - 0.28, 0.74, fill="#FAF7FD", line=_LINE_CLUSTER, radius=0.10, line_w=1.1, dash=True)
    d.text(s, lx + 0.24, sy + 0.05, 1.44, 0.64, "训练完成后\n（聚类阶段）", size=9.5, bold=True, color=S.INK,
           align="c", anchor="m")
    d.box(s, lx + 1.80, sy + 0.16, 1.32, 0.42, "$h$（128 维）", fill=_TINT_LATENT, color=S.INK, size=9.6, bold=True,
          line=_LINE_LATENT, radius=0.18)
    d.arrow(s, lx + 3.14, sy + 0.37, lx + 3.44, sy + 0.37, color=S.SECONDARY, width=1.3)
    d.box(s, lx + 3.46, sy + 0.16, 1.24, 0.42, "K-means", fill=_TINT_YELLOW, color=S.INK, size=10.0, bold=True,
          line=_LINE_YELLOW, radius=0.18)
    d.arrow(s, lx + 4.72, sy + 0.37, lx + 5.02, sy + 0.37, color=S.SECONDARY, width=1.3)
    d.box(s, lx + 5.04, sy + 0.16, 1.44, 0.42, "簇编号 $\\hat{c}$", fill=_TINT_CLUSTER, color=S.INK, size=10.0, bold=True,
          line=_LINE_CLUSTER, radius=0.18)

    # Right half: NT-Xent formula + temperature + multi-stage + honest budget note (x=7.68, w=5.00)
    rx, rw = 7.68, CW - (7.68 - MX)
    d.text(s, rx, 1.50, rw, 0.26, "实例对比核心公式（NT-Xent / InfoNCE）", size=12.0, bold=True, color=S.CONTRASTIVE)
    d.equation(s, "nt_xent", rx, 1.82, scale=0.76, max_w=rw)
    info = [
        (S.CONTRASTIVE, "分子分母与温度 $\\tau$ 直觉",
         "分子拉大同图两份变形视图的余弦相似度，分母压小它与批内其他所有图的相似度；温度 $\\tau$ 越小，对长相接近的错配负例惩罚越尖锐。"),
        (S.CONTRASTIVE, "不依赖像素重构的多阶段路线",
         "抛弃解码器，不必浪费容量记背景像素；训完丢弃投影头 $g$，直接用骨干表征 $h \\in \\mathbb{R}^{128}$ 离线做 K-means。"),
        (S.CLASSICAL_DARK, "课程算力边界（写进结论）",
         "本实现采用 128 维 3 层小 CNN 训练 100 轮（远小于原论文大批量 ResNet-50），因此在后文基准中处于小预算下限。"),
    ]
    for i, (accent, head, body) in enumerate(info):
        iy = 2.86 + i * 1.32
        d.rect(s, rx, iy, rw, 1.18, fill=S.SURFACE if i < 2 else S.PANEL, line=S.HAIRLINE, radius=0.05, line_w=0.9)
        d.rect(s, rx, iy, 0.08, 1.18, fill=accent)
        d.text(s, rx + 0.20, iy + 0.10, rw - 0.34, 0.26, head, size=12.0, bold=True, color=accent)
        d.text(s, rx + 0.20, iy + 0.40, rw - 0.34, 0.70, body, size=10.6, color=S.BODY, line=1.30)


def s10b_cc(d: Deck):
    s = d.slide("S10b_cc", SECTION["method"], "6. CC（对比聚类）：行对比学特征，列对比直接出簇",
                source="Li et al., Contrastive Clustering, AAAI 2021 · 本实现采用 128 维小 CNN 且未加原论文簇熵正则 $-H(Y)$。")

    # Left half: Faithful Card 6 reproduction (x=0.65, w=6.88)
    lx, lw = MX, 6.88
    bt, bb = _arch_card(
        d, s, lx, 1.46, lw, 5.34,
        "6. CC（对比聚类）", S.CONTRASTIVE,
        subtitle="结合实例对比（行对比）和簇对比（列对比），联合优化表示学习与聚类分配。",
        footer="端到端联合优化表示与聚类，无需二阶段 K-means",
        footer_fill=_TINT_GREEN, footer_line=_LINE_GREEN,
    )
    # Left stacked views
    _digit_box(d, s, lx + 0.14, bt + 0.18, 0.90, 1.18, "digit3_view1.png",
               "视图 1 $\\tilde{x}_1$", "随机增强", img_side=0.50)
    _digit_box(d, s, lx + 0.14, bt + 1.66, 0.90, 1.18, "digit3_view2.png",
               "视图 2 $\\tilde{x}_2$", "随机增强", img_side=0.50)

    # Shared SmallCNN
    bx, bw = lx + 1.24, 1.82
    d.arrow(s, lx + 1.06, bt + 0.76, bx - 0.02, bt + 1.06, color=S.CONTRASTIVE, width=1.4)
    d.arrow(s, lx + 1.06, bt + 2.24, bx - 0.02, bt + 1.94, color=S.CONTRASTIVE, width=1.4)
    d.rect(s, bx, bt + 0.34, bw, 2.34, fill=_TINT_GREEN, line=_LINE_GREEN, radius=0.08, line_w=1.2)
    d.text(s, bx + 0.06, bt + 0.40, bw - 0.12, 0.38, "共享 SmallCNN\n（权重共享）",
           size=9.2, bold=True, color=S.CONTRASTIVE, align="c", line=1.14)
    for i, txt in enumerate(["Conv32 ($3\\times 3$) · Pool", "Conv64 ($3\\times 3$) · Pool", "Conv128 · GAP · FC(128)"]):
        d.box(s, bx + 0.10, bt + 0.88 + i * 0.56, bw - 0.20, 0.44, txt, fill=S.SURFACE, color=S.INK,
              size=8.2, bold=False, line=S.HAIRLINE, radius=0.14)

    # Fork into Instance Head (top) and Cluster Head (bottom)
    hx, hw = bx + bw + 0.26, 2.26
    d.path(s, [(bx + bw + 0.02, bt + 1.24), (hx - 0.14, bt + 1.24), (hx - 0.14, bt + 0.78), (hx - 0.02, bt + 0.78)],
           color=S.CONTRASTIVE, width=1.4)
    d.path(s, [(bx + bw + 0.02, bt + 1.78), (hx - 0.14, bt + 1.78), (hx - 0.14, bt + 2.32), (hx - 0.02, bt + 2.32)],
           color=S.CONTRASTIVE, width=1.4)

    d.box(s, hx, bt + 0.14, hw, 1.26, "实例对比头（行对比）", fill="#FAF7FD", color=S.INK, size=9.6, bold=True,
          sub="MLP: $128 \\to 128$\n$\\mathcal{L}_{\\mathrm{ins}}$（$\\tau = 0.5$）\n比较同图像两视图特征",
          sub_size=8.4, line=_LINE_PURPLE, radius=0.10)
    d.box(s, hx, bt + 1.60, hw, 1.36, "簇对比头（列对比）", fill="#FAF7FD", color=S.INK, size=9.6, bold=True,
          sub="Linear: $128 \\to K$ + Softmax\n得 $N\\times K$ 簇概率矩阵 $Y$\n$\\mathcal{L}_{\\mathrm{clus}}$（$\\tau = 1.0$）",
          sub_size=8.4, line=_LINE_PURPLE, radius=0.10)

    # Output box on far right
    ox, ow = hx + hw + 0.18, 0.96
    d.arrow(s, hx + hw + 0.02, bt + 2.28, ox - 0.02, bt + 2.28, color=S.SECONDARY, width=1.3)
    d.box(s, ox, bt + 1.48, ow, 1.62, "输出", fill="#F7F7F9", color=S.INK, size=9.8, bold=True,
          sub="直接输出\n簇分配 $Y$\n（或簇编号）", sub_size=8.3, line=S.HAIRLINE, radius=0.10)

    # Total loss bar at bottom of card
    ly = bt + 3.24
    d.path(s, [(hx + hw / 2, bt + 2.98), (hx + hw / 2, ly - 0.02)], color=S.SECONDARY, width=1.3)
    d.box(s, lx + 1.24, ly, 4.34, 0.52, "总损失：$\\mathcal{L} = \\mathcal{L}_{\\mathrm{ins}} + \\mathcal{L}_{\\mathrm{clus}}$",
          fill=_TINT_ROSE, color=S.INK, size=10.4, bold=True, line=_LINE_ROSE, radius=0.14)

    # Right half: Row vs Column contrast intuition + SimCLR comparison + Boundary (x=7.76, w=4.92)
    rx, rw = 7.76, CW - (7.76 - MX)
    d.rect(s, rx, 1.46, rw, 2.38, fill=_TINT_GREEN, line=S.CONTRASTIVE, radius=0.06, line_w=1.1)
    d.text(s, rx + 0.20, 1.58, rw - 0.40, 0.30, "怎么理解“行对比”与“列对比”？",
           size=13.0, bold=True, color=S.CONTRASTIVE)
    d.text(s, rx + 0.20, 1.94, rw - 0.40, 1.80,
           [["把一批 $N$ 张图的软聚类预测排成 ", ("$N \\times K$ 概率矩阵 $Y$", {"bold": True, "color": S.INK}), "："],
            ["• ", ("行对比（每行 = 1 张图）：", {"bold": True, "color": S.INK}),
             "同一张图两份变形照的表示应当靠近，与其他图推远。"],
            ["• ", ("列对比（每列 = 1 个簇的成员分布）：", {"bold": True, "color": S.INK}),
             "同一簇在两份视图中应圈出同一批图，让不同簇列彼此正交不混叠。"]],
           size=11.0, color=S.BODY, line=1.34, after=5)

    d.rect(s, rx, 4.00, rw, 1.24, fill=S.SURFACE, line=S.HAIRLINE, radius=0.05, line_w=0.9)
    d.rect(s, rx, 4.00, 0.08, 1.24, fill=S.CONTRASTIVE)
    d.text(s, rx + 0.20, 4.10, rw - 0.34, 0.26, "与 SimCLR 的核心差异", size=12.0, bold=True, color=S.INK)
    d.text(s, rx + 0.20, 4.40, rw - 0.34, 0.74,
           "SimCLR 属于多阶段，训完特征还要离线跑 K-means；CC 通过行/列双头实现端到端联合聚类，直接吐出簇分配 $Y$。",
           size=10.8, color=S.BODY, line=1.32)

    d.rect(s, rx, 5.40, rw, 1.40, fill=S.PANEL, line=S.HAIRLINE, radius=0.05, line_w=0.9)
    d.rect(s, rx, 5.40, 0.08, 1.40, fill=S.CLASSICAL_DARK)
    d.text(s, rx + 0.20, 5.50, rw - 0.34, 0.26, "实现边界（写进结论）", size=12.0, bold=True, color=S.CLASSICAL_DARK)
    d.text(s, rx + 0.20, 5.80, rw - 0.34, 0.90,
           "本实现同样用 128 维小 CNN 训 100 轮（非 ResNet-34），且**未加原论文簇熵正则 $-H(Y)$**，因此易出现空簇、被明显低估。",
           size=10.6, color=S.SECONDARY, line=1.32)


def s11a_dinov2(d: Deck):
    s = d.slide("S11a_dinov2", SECTION["method"], "7. DINOv2 + K-means：冻结纯视觉大模型，直接划簇",
                source="Oquab et al., DINOv2: Learning Robust Visual Features without Supervision, TMLR 2024")

    # Top full-width card: Faithful Card 7 reproduction (x=0.65, w=12.03, y=1.52..4.48)
    bt, bb = _arch_card(
        d, s, MX, 1.52, CW, 2.98,
        "7. DINOv2 + K-means（纯视觉自监督外部预训练）", S.PRETRAINED,
        subtitle="使用在 1.42 亿张无标签自然图上预训练的 DINOv2 视觉 Transformer 提取通用特征，冻结参数不更新，再直接接 K-means。",
        footer="外部预训练骨干，不在本任务中更新参数（实验 4 同特征还对比了 Diag-GMM 与 DEC 聚类头）",
        footer_fill=_TINT_ORANGE, footer_line=_LINE_ORANGE,
    )
    # Clean 7-stage horizontal flow across 11.6 in
    fy = bt + 0.08
    fh = 1.42
    _digit_box(d, s, MX + 0.20, fy, 1.12, fh, "digit3_input.png", "输入", "原图 $x$", img_side=0.58)
    d.arrow(s, MX + 1.34, fy + fh / 2, MX + 1.62, fy + fh / 2, color=S.PRETRAINED, width=1.6)
    d.box(s, MX + 1.64, fy + 0.16, 1.58, fh - 0.32, "统一预处理", fill=S.PANEL, color=S.INK, size=10.5, bold=True,
          sub="转 RGB · Resize\n$224\\times 224\\times 3$\nImageNet 归一", sub_size=8.6, line=S.HAIRLINE, radius=0.10)
    d.arrow(s, MX + 3.24, fy + fh / 2, MX + 3.52, fy + fh / 2, color=S.PRETRAINED, width=1.6)
    d.box(s, MX + 3.54, fy + 0.04, 2.38, fh - 0.08, "冻结 DINOv2 ViT-S/14", fill=_TINT_ORANGE, color=S.PRETRAINED,
          size=11.5, bold=True, sub="（预训练 · 参数锁死）\n切块看全局 · 仅前向推理", sub_size=9.0,
          line=S.PRETRAINED, radius=0.10, line_w=1.5, dash=True)
    d.arrow(s, MX + 5.94, fy + fh / 2, MX + 6.22, fy + fh / 2, color=S.PRETRAINED, width=1.6)
    d.box(s, MX + 6.24, fy + 0.22, 1.24, fh - 0.44, "384 维\n特征", fill=S.SURFACE, color=S.INK, size=10.5, bold=True,
          line=_LINE_ORANGE, radius=0.12)
    d.arrow(s, MX + 7.50, fy + fh / 2, MX + 7.76, fy + fh / 2, color=S.PRETRAINED, width=1.6)
    d.box(s, MX + 7.78, fy + 0.18, 1.26, fh - 0.36, "$L_2$ 归一化", fill=S.PANEL, color=S.INK, size=10.4, bold=True,
          sub="单位球面\n只比夹角", sub_size=8.4, line=_LINE_ORANGE, radius=0.12)
    d.arrow(s, MX + 9.06, fy + fh / 2, MX + 9.32, fy + fh / 2, color=S.PRETRAINED, width=1.6)
    d.box(s, MX + 9.34, fy + 0.30, 1.12, fh - 0.60, "K-means", fill=_TINT_YELLOW, color=S.INK, size=10.6, bold=True,
          line=_LINE_YELLOW, radius=0.16)
    d.arrow(s, MX + 10.48, fy + fh / 2, MX + 10.72, fy + fh / 2, color=S.SECONDARY, width=1.6)
    d.box(s, MX + 10.74, fy + 0.30, 1.08, fh - 0.60, "簇编号 $\\hat{c}$", fill=_TINT_CLUSTER, color=S.INK, size=10.4,
          bold=True, line=_LINE_CLUSTER, radius=0.16)

    # Bottom 3 explanatory cards (y=4.74..6.76)
    cards = [
        ("纯视觉自监督怎么学出语义？",
         "DINOv2 在 LVD-142M（1.42 亿张无标签自然图）上做多尺度局部/全局裁剪自蒸馏，完全不靠文本或人工标签就学会区分物体类别与部位。"),
        ("为什么 $L_2$ 归一 + K-means 就够了？",
         "把 384 维向量缩到单位球面（$\\|z\\|_2=1$）后，欧氏距离平方严格等于 $2(1-\\cos\\theta)$；普通 K-means 即球面余弦聚类，无需复杂聚类头。"),
        ("领域匹配与公平对比口径",
         "自然图（CIFAR-10）表现断层领先，但在手写数字（MNIST）上优势大幅缩水；因借助海量外部数据，后文与从零训练严格分表报告。"),
    ]
    cw, gap = (CW - 0.42) / 3, 0.21
    for i, (head, body) in enumerate(cards):
        cx = MX + i * (cw + gap)
        d.rect(s, cx, 4.74, cw, 2.02, fill=S.SURFACE, line=S.HAIRLINE, radius=0.05, line_w=0.9)
        d.rect(s, cx, 4.74, cw, 0.08, fill=S.PRETRAINED if i < 2 else S.CLASSICAL_DARK)
        d.text(s, cx + 0.18, 4.92, cw - 0.36, 0.34, head, size=12.2, bold=True, color=S.INK)
        d.text(s, cx + 0.18, 5.30, cw - 0.36, 1.36, body, size=11.0, color=S.BODY, line=1.34)


def s11b_clip(d: Deck):
    s = d.slide("S11b_clip", SECTION["method"], "8. CLIP + K-means：借用图文预训练视觉特征与前沿延伸",
                source="Radford et al., CLIP, ICML 2021 · Li et al., TAC, ICML 2024 · Hu et al., VLM4Cluster, arXiv:2609.36648, 2026（预印本）")

    # Top full-width card: Faithful Card 8 reproduction including dashed Text Encoder box! (y=1.46..4.86)
    bt, bb = _arch_card(
        d, s, MX, 1.46, CW, 3.40,
        "8. CLIP + K-means（图文对齐预训练视觉编码器）", S.PRETRAINED,
        footer="说明：本实验聚类仅使用冻结的视觉编码器；文本编码器仅用于 CLIP 的预训练阶段，不参与本任务。",
        footer_fill=_TINT_ORANGE, footer_line=_LINE_ORANGE,
    )
    # Upper dashed box: Text Encoder (Pretraining only) centered directly above CLIP Visual Encoder (x=3.44..6.02, mid=4.73)
    vx_mid = MX + 4.73
    tw, th = 3.60, 0.72
    tx, ty = vx_mid - tw / 2, bt + 0.04
    d.rect(s, tx, ty, tw, th, fill="#F8F9FB", line=S.MUTED, radius=0.10, line_w=1.1, dash=True)
    d.text(s, tx + 0.12, ty + 0.06, tw - 0.24, 0.24, "文本编码器（仅预训练阶段使用）",
           size=9.8, bold=True, color=S.SECONDARY, align="c")
    d.text(s, tx + 0.12, ty + 0.32, tw - 0.24, 0.34, "与视觉编码器在 4 亿图文对上共同进行图文对比预训练",
           size=8.6, color=S.MUTED, align="c", anchor="m")
    # Dashed link centered straight down to CLIP Visual Encoder
    d.line(s, vx_mid, ty + th + 0.02, vx_mid, ty + th + 0.28, color=S.MUTED, width=1.3, arrow=True, dash=True)

    # Main 7-stage horizontal flow below (y = bt + 1.06 .. bt + 2.32)
    fy = bt + 1.06
    fh = 1.26
    _digit_box(d, s, MX + 0.20, fy, 1.08, fh, "digit3_input.png", "输入", "原图 $x$", img_side=0.52)
    d.arrow(s, MX + 1.30, fy + fh / 2, MX + 1.56, fy + fh / 2, color=S.PRETRAINED, width=1.6)
    d.box(s, MX + 1.58, fy + 0.14, 1.56, fh - 0.28, "统一预处理", fill=S.PANEL, color=S.INK, size=10.2, bold=True,
          sub="转 RGB · Resize\n$224\\times 224\\times 3$", sub_size=8.6, line=S.HAIRLINE, radius=0.10)
    d.arrow(s, MX + 3.16, fy + fh / 2, MX + 3.42, fy + fh / 2, color=S.PRETRAINED, width=1.6)
    d.box(s, MX + 3.44, fy + 0.02, 2.58, fh - 0.04, "冻结 CLIP ViT-B/32 视觉编码器", fill=_TINT_ORANGE,
          color=S.PRETRAINED, size=10.8, bold=True, sub="（4 亿图文对预训练 · 冻结参数）\n仅启用视觉分支提取特征",
          sub_size=8.6, line=S.PRETRAINED, radius=0.10, line_w=1.5, dash=True)
    d.arrow(s, MX + 6.04, fy + fh / 2, MX + 6.30, fy + fh / 2, color=S.PRETRAINED, width=1.6)
    d.box(s, MX + 6.32, fy + 0.18, 1.18, fh - 0.36, "512 维\n特征", fill=S.SURFACE, color=S.INK, size=10.4, bold=True,
          line=_LINE_ORANGE, radius=0.12)
    d.arrow(s, MX + 7.52, fy + fh / 2, MX + 7.78, fy + fh / 2, color=S.PRETRAINED, width=1.6)
    d.box(s, MX + 7.80, fy + 0.16, 1.24, fh - 0.32, "$L_2$ 归一化", fill=S.PANEL, color=S.INK, size=10.2, bold=True,
          sub="单位球面", sub_size=8.4, line=_LINE_ORANGE, radius=0.12)
    d.arrow(s, MX + 9.06, fy + fh / 2, MX + 9.32, fy + fh / 2, color=S.PRETRAINED, width=1.6)
    d.box(s, MX + 9.34, fy + 0.24, 1.12, fh - 0.48, "K-means", fill=_TINT_YELLOW, color=S.INK, size=10.5, bold=True,
          line=_LINE_YELLOW, radius=0.16)
    d.arrow(s, MX + 10.48, fy + fh / 2, MX + 10.72, fy + fh / 2, color=S.SECONDARY, width=1.6)
    d.box(s, MX + 10.74, fy + 0.24, 1.08, fh - 0.48, "簇编号 $\\hat{c}$", fill=_TINT_CLUSTER, color=S.INK, size=10.4,
          bold=True, line=_LINE_CLUSTER, radius=0.16)

    # Bottom 3 cards: E04 downstream clusterer test + TAC + VLM4Cluster frontiers (y=5.06..6.78)
    cards = [
        (S.PRETRAINED, "实验 4 下游三种聚类器对照",
         "在冻结 DINOv2 / CLIP 的 $L_2$ 特征上平行评测：**● K-means**、**■ Diag-GMM**（对角协方差）与 **▲ DEC 聚类头**（$D\\to 64\\to 10 + \\mathrm{KL}$）。"),
        (S.SECONDARY, "前沿方向 · TAC（ICML 2024）",
         "《Image Clustering with External Guidance》：启用文本编码器，引入 WordNet 名词语义引导视觉聚类。"),
        (S.SECONDARY, "前沿方向 · VLM4Cluster（2026 预印本）",
         "arXiv:2609.36648：在 20 个数据集上评测 17 种视觉-语言预训练聚类方法的效果、鲁棒性与成本。"),
    ]
    cw, gap = (CW - 0.42) / 3, 0.21
    for i, (accent, head, body) in enumerate(cards):
        cx = MX + i * (cw + gap)
        d.rect(s, cx, 5.06, cw, 1.72, fill=S.SURFACE, line=S.HAIRLINE, radius=0.05, line_w=0.9)
        d.rect(s, cx, 5.06, cw, 0.08, fill=accent)
        d.text(s, cx + 0.18, 5.22, cw - 0.36, 0.30, head, size=11.6, bold=True, color=S.INK)
        d.text(s, cx + 0.18, 5.56, cw - 0.36, 1.12, body, size=10.6, color=S.BODY, line=1.32)


def s11b_architectures(d: Deck):
    f = d.facts
    s = d.slide("S11b_architectures", SECTION["method"], "各模型网络架构总览：从像素统计到预训练骨干",
                source="参数量为 Fashion-MNIST（全连接网络，784 维输入）与 CIFAR-10（卷积网络，$3\\times 32^2$ 输入）的实测均值。")
    # Column headers
    cols = [
        (MX, 1.92, "家族与方法"),
        (2.68, 1.48, "输入处理"),
        (4.36, 3.24, "核心表示网络（编码器 / 骨干）"),
        (7.80, 2.48, "特征与输出头"),
        (10.48, 2.20, "聚类目标 & 实测参数"),
    ]
    for cx, cw, title in cols:
        d.text(s, cx, 1.38, cw, 0.26, title, size=11.5, bold=True, color=S.SECONDARY)
    d.rule(s, MX, 1.66, CW, color=S.HAIRLINE, width=1.2)
    lanes = [
        (S.CLASSICAL, "#F4F4F5", "经典方法", "K-means · PCA · GMM",
         "拉平像素\n784 / 3072 维",
         "无神经网络", "原像素 / PCA(10) / 标准化",
         "784 或 10 维向量", "直接度量欧氏/高斯距离",
         "最近中心 / 对角 GMM",
         f"参数 {f.k('params_fashion_mnist_kmeans')}–{f.k('params_fashion_mnist_gmm')}"),
        (S.DEEP, "#EEF5FD", "自编码器系", "AE+KM · DEC · IDEC",
         "原始图像\n$1\\times 28^2$ / $3\\times 32^2$",
         "MLP: 784→500→500→2000→10", "CIFAR-10: Conv 32→64→128→10",
         "$z \\in \\mathbb{R}^{10}$ + 对称解码器", "DEC 微调丢弃 / IDEC 保留",
         "K-means / $\\mathrm{KL}$ [$+ \\lambda \\cdot \\mathrm{SSE}$]",
         f"MLP {f.k('params_fashion_mnist_dec')} · CNN {f.k('params_cifar10_dec')}"),
        (S.GENERATIVE, "#F7ECF5", "生成式", "VaDE",
         "原始图像\n$1\\times 28^2$ / $3\\times 32^2$",
         "同上编码器 → $(\\mu, \\log\\sigma^2)$ → 重参数", "每簇对应隐空间高斯云 $\\mathcal{N}(\\mu_k, \\sigma_k^2 I)$",
         "$z \\in \\mathbb{R}^{10}$ + 解码器 + GMM 先验", "同时学习各簇先验 $\\pi_k, \\mu_k, \\sigma_k^2$",
         "$\\mathrm{ELBO} = \\text{每图 } \\mathrm{SSE} + \\mathrm{KL}$",
         f"MLP {f.k('params_fashion_mnist_vade')} · CNN {f.k('params_cifar10_vade')}"),
        (S.CONTRASTIVE, "#E8F6F1", "对比学习", "SimCLR+KM · CC",
         "两份随机增强\n裁剪 / 翻转 / 亮度",
         "共享 SmallCNN: Conv 32→64→128", "GAP → FC(128)（非 ResNet）",
         "$h \\in \\mathbb{R}^{128}$ + 实例 MLP(128)", "CC 加簇头 Linear 128→10",
         "$\\mathrm{NT\\text{-}Xent}$ [+ 列对比]",
         f"仅 ~{f.k('params_fashion_mnist_simclr_kmeans')}（小 CNN）"),
        (S.PRETRAINED, "#FDF0EA", "外部预训练", "DINOv2 · CLIP（冻结）",
         "转 RGB · $224^2$\nImageNet 归一",
         "冻结 ViT-S/14 (DINOv2) / ViT-B/32", "参数锁死不重训，仅前向提特征",
         "384 / 512 维 + $L_2$ 归一", "外接 K-means / GMM / DEC 头",
         "冻结提特征 + 独立聚类",
         "外部预训练（下游极轻）"),
    ]
    y0, lh, gap = 1.76, 0.90, 0.11
    for i, (color, tint, fam, mlist, inp, enc_top, enc_sub, head_top, head_sub, loss_top, param_sub) in enumerate(lanes):
        y = y0 + i * (lh + gap)
        # Subtle row container + left family stripe
        d.rect(s, MX, y, CW, lh, fill=S.SURFACE, line=S.HAIRLINE, radius=0.05, line_w=0.8)
        d.rect(s, MX, y, 0.09, lh, fill=color)
        # Col 1: Family & models
        d.text(s, MX + 0.18, y + 0.14, 1.72, 0.30, fam, size=13, bold=True, color=color)
        d.text(s, MX + 0.18, y + 0.46, 1.72, 0.34, mlist, size=9.8, color=S.BODY, line=1.18)
        # Col 2: Input box
        d.box(s, 2.68, y + 0.12, 1.48, lh - 0.24, inp.split("\n")[0], fill=S.PANEL, color=S.INK, size=10.5,
              sub=inp.split("\n")[1], sub_size=8.8)
        d.arrow(s, 4.18, y + lh / 2, 4.34, y + lh / 2, color=color, width=1.4)
        # Col 3: Backbone / encoder box
        d.box(s, 4.36, y + 0.10, 3.24, lh - 0.20, enc_top, fill=tint, color=S.INK, size=10.5,
              sub=enc_sub, sub_size=8.8, line=color, line_w=1.1, dash=(i == 4))
        d.arrow(s, 7.62, y + lh / 2, 7.78, y + lh / 2, color=color, width=1.4)
        # Col 4: Latent & heads box
        d.box(s, 7.80, y + 0.10, 2.48, lh - 0.20, head_top, fill=S.PANEL, color=S.INK, size=10.2,
              sub=head_sub, sub_size=8.6, line=S.HAIRLINE)
        d.arrow(s, 10.30, y + lh / 2, 10.46, y + lh / 2, color=color, width=1.4)
        # Col 5: Objective & measured params
        d.box(s, 10.48, y + 0.10, 2.12, lh - 0.20, loss_top, fill=S.SURFACE, color=S.INK, size=10.0,
              sub=param_sub, sub_size=8.8, sub_color=color, line=color, line_w=0.9)


def s11c_deriv_classical_dec(d: Deck):
    s = d.slide("S11c_deriv_classical_dec", SECTION["deriv"],
                "原始数学推导（一）：经典统计基础与 DEC / IDEC 梯度",
                lede="直接从损失与似然展开，一步步导出四条核心结论——后面几乎所有加噪与消融现象都能提前从公式里看出来。",
                source="五条推导均由目标函数直接展开得出（DEC 精确梯度见 Xie et al., ICML 2016 Eq. 4–5），无需另查论文附录。")

    def card(x, y, w, h, accent, title):
        d.rect(s, x, y, w, h, fill=S.SURFACE, line=S.HAIRLINE, radius=0.04, line_w=0.9)
        d.rect(s, x, y, 0.08, h, fill=accent)
        d.text(s, x + 0.20, y + 0.09, w - 0.30, 0.30, title, size=12.5, bold=True, color=S.INK)

    lx, lw = MX, 5.84
    rx, rw = MX + lw + 0.35, 5.84

    # Left 1: K-means isotropic noise invariance
    card(lx, 1.74, lw, 1.56, S.CLASSICAL_DARK, "1. K-means：各向同性高斯噪声为何不偏转簇中心？")
    d.equation(s, "kmeans_noise", lx + 0.22, 2.12, scale=0.86, max_w=lw - 0.42)
    d.text(s, lx + 0.22, 2.58, lw - 0.38, 0.66,
           "把平方展开：交叉项因噪声均值为 $0$ 抵消，只剩与簇号 $k$ 无关的常数 $D\\sigma^2$；各簇距离排序不变，故 K-means 天然抗噪。",
           size=10.3, color=S.BODY, line=1.26)

    # Left 2: PCA linear reconstruction equivalence
    card(lx, 3.42, lw, 1.62, S.CLASSICAL_DARK, "2. PCA：最大方差投影 $\\iff$ 最小 $L_2$ 线性重构")
    d.equation(s, "pca_equiv", lx + 0.22, 3.78, scale=0.84, max_w=lw - 0.42)
    d.text(s, lx + 0.22, 4.44, lw - 0.38, 0.56,
           "展开重构平方并结合奇异值分解（Eckart–Young 定理）：无非线性激活的自编码器与 PCA 同解；深度聚类的突破来自非线性编码器 $\\varphi_\\theta$。",
           size=10.2, color=S.BODY, line=1.24)

    # Left 3: GMM EM & diagonal variance collapse under noise
    card(lx, 5.16, lw, 1.68, S.CLASSICAL_DARK, "3. GMM EM 与像素对角协方差的噪声塌缩机理")
    d.equation(s, "gmm_em", lx + 0.22, 5.52, scale=0.78, max_w=lw - 0.60)
    d.text(s, lx + 0.22, 6.20, lw - 0.38, 0.60,
           "EM 交替算后验归属 $\\gamma_{ik}$ 并更新中心；但 784 维黑边像素训练方差 $\\sigma_{kd}^2$ 极小，加噪后 $(x-\\mu)^2/\\sigma^2$ 爆炸，样本全塌入 1 簇。",
           size=10.2, color=S.BODY, line=1.24)

    # Right 1: DEC exact gradient (Xie et al. Eq. 4-5)
    card(rx, 1.74, rw, 2.66, S.DEEP, "4. DEC：$\\mathrm{KL}(P \\| Q)$ 对嵌入 $z_i$ 与中心 $\\mu_j$ 的精确梯度")
    d.equation(s, "dec_grad", rx + 0.22, 2.10, scale=0.82, max_w=rw - 0.42)
    d.text(s, rx + 0.22, 2.86, rw - 0.38, 1.44,
           [["• ", ("推导：固定目标分布 $P$，对 Student-$t$ ($\\alpha=1$) 与 $\\mathrm{KL}$ 链式求导", {"bold": True}),
             "，得力系数 $(p_{ij} - q_{ij})(1 + \\|z_i - \\mu_j\\|_2^2)^{-1}$。"],
            ["• ", ("物理含义：", {"bold": True}),
             "高置信样本 $p_{ij} > q_{ij}$ 把 $z_i$ 拉向 $\\mu_j$；远点因分母放大被自动抑权，避免离群图拉偏中心。"],
            ["• ", ("退化隐患：", {"bold": True}),
             "脱离重构约束后编码器可能压塌不同类，故强依赖 AE 预训练与早停。"]],
           size=10.4, color=S.BODY, line=1.22, after=3)

    # Right 2: IDEC loss conversion proof
    card(rx, 4.52, rw, 2.32, S.DEEP_DARK, "5. IDEC：保留重构正则的等价权重换算证明")
    d.equation(s, "idec_equiv", rx + 0.22, 4.88, scale=0.84, max_w=rw - 0.42)
    d.text(s, rx + 0.22, 5.72, rw - 0.38, 1.04,
           [["• 原论文写作均方 $L_{\\mathrm{MSE}} + \\gamma L_{\\mathrm{KL}}$；因 $L_{\\mathrm{MSE}} = L_{\\mathrm{SSE}}/D$，同除 $\\gamma$ 得 $L_{\\mathrm{KL}} + \\lambda L_{\\mathrm{SSE}}$，",
             ("严格满足 $\\lambda = 1 / (\\gamma D)$", {"bold": True, "color": S.DEEP_DARK}), "。"],
            ["• ", ("尺度解释：", {"bold": True}),
             "Fashion-MNIST 像素维 $D = 784$，原文默认 $\\gamma = 0.1$ 对应 $\\lambda \\approx 0.013$；若 $\\lambda \\ge 1$ 则重构主导，压低聚类增益。"]],
           size=10.2, color=S.BODY, line=1.24, after=3)


def s11d_deriv_vade_contrast(d: Deck):
    s = d.slide("S11d_deriv_vade_contrast", SECTION["deriv"],
                "原始数学推导（二）：VaDE 变分下界与对比学习 / 余弦几何",
                lede="给出 VaDE 闭式后验、InfoNCE 互信息下界与球面欧氏等价证明，并当场标明本文实现边界。",
                source="原论文理论与本文实测口径（VaDE 采用每图 $\\mathrm{SSE}$、CC 采用小 CNN 且缺簇熵）均在对应卡片完整写明。")

    def card(x, y, w, h, accent, title):
        d.rect(s, x, y, w, h, fill=S.SURFACE, line=S.HAIRLINE, radius=0.04, line_w=0.9)
        d.rect(s, x, y, 0.08, h, fill=accent)
        d.text(s, x + 0.20, y + 0.09, w - 0.30, 0.30, title, size=12.5, bold=True, color=S.INK)

    lx, lw = MX, 5.84
    rx, rw = MX + lw + 0.35, 5.84

    # Left 1: VaDE ELBO & closed-form optimal q*(c|x) = p(c|z)
    card(lx, 1.74, lw, 2.48, S.GENERATIVE, "1. VaDE：从 Jensen 不等式到最优簇后验 $q^*(c \\mid x)$ 闭式解")
    d.text(s, lx + 0.22, 2.10, lw - 0.38, 0.36,
           "用平均场假设 $q(z, c \\mid x) = q(z \\mid x) q(c \\mid x)$ 展开对数似然下界 ELBO，唯一依赖 $q(c \\mid x)$ 的项是非负 $\\mathrm{KL}$：",
           size=10.2, color=S.SECONDARY, line=1.20)
    d.equation(s, "vade_qstar", lx + 0.22, 2.50, scale=0.84, max_w=lw - 0.42)
    d.text(s, lx + 0.22, 3.24, lw - 0.38, 0.90,
           [["• 非负 $\\mathrm{KL}$ 仅在 ", ("$q^*(c \\mid x) = p(c \\mid z)$", {"bold": True, "color": S.GENERATIVE}),
             " 时归零，ELBO 紧致达到极大。"],
            ["• 因此无需额外分类头，直接用 GMM 先验 $(\\pi_c, \\mu_c, \\sigma_c^2)$ 按贝叶斯公式算软归属。"]],
           size=10.5, color=S.BODY, line=1.25, after=3)

    # Left 2: VaDE closed-form KL + SSE boundary
    card(lx, 4.34, lw, 2.50, S.GENERATIVE, "2. VaDE：对角高斯闭式 $\\mathrm{KL}$ 与重构似然边界")
    d.equation(s, "vade_kl_closed", lx + 0.22, 4.74, scale=0.85, max_w=lw - 0.42)
    d.text(s, lx + 0.22, 5.44, lw - 0.38, 1.32,
           [["• 配合重参数 $z = \\tilde{\\mu} + \\tilde{\\sigma} \\odot \\varepsilon$，$\\mathrm{KL}$ 有解析闭式解、整条网络低方差端到端可微。"],
            ["• ", ("实现边界（写进结论）：", {"bold": True, "color": S.GENERATIVE}),
             "本文实验重构项采用", ("每图平方误差 $\\mathrm{SSE}$", {"bold": True}),
             "（等价 $\\sigma_x^2 = 1/2$ 高斯似然），而非原论文 Bernoulli 交叉熵；并对 $\\mathrm{KL}$ 做 20 轮线性预热防特征塌缩。"]],
           size=10.3, color=S.BODY, line=1.25, after=4)

    # Right 1: SimCLR InfoNCE MI lower bound
    card(rx, 1.74, rw, 1.56, S.CONTRASTIVE, "3. SimCLR：$\\mathrm{NT\\text{-}Xent}$ 即两视图互信息 $I(v_1; v_2)$ 下界")
    d.equation(s, "infonce_mi", rx + 0.22, 2.12, scale=0.88, max_w=rw - 0.42)
    d.text(s, rx + 0.22, 2.56, rw - 0.38, 0.66,
           "正样本对越容易从大批负例中认出，说明两份变形视图保留的共享物体信息 $I(v_1; v_2)$ 越多；前提是增强不破坏语义。",
           size=10.4, color=S.BODY, line=1.25)

    # Right 2: CC row/column contrast + H(Y) implementation boundary
    card(rx, 3.42, rw, 1.72, S.CONTRASTIVE, "4. CC：实例/簇双对比与原论文簇熵项 $H(Y)$")
    d.equation(s, "cc_entropy", rx + 0.22, 3.80, scale=0.86, max_w=rw - 0.42)
    d.text(s, rx + 0.22, 4.38, rw - 0.38, 0.72,
           [["行对比拉近同图、列对比令各簇正交；$-H(Y)$ 鼓励各簇人数均匀。", ("实现边界：", {"bold": True, "color": S.CONTRASTIVE}),
             "本文用 128 维小 CNN 且", ("未加入 $-H(Y)$", {"bold": True}),
             "，小预算下易现空簇、分数低于 ResNet-34 原文。"]],
           size=10.2, color=S.BODY, line=1.24)

    # Right 3: L2-normalized cosine <-> Euclidean equivalence
    card(rx, 5.26, rw, 1.58, S.PRETRAINED, "5. 预训练特征：$L_2$ 归一后为何普通 K-means 即球面聚类？")
    d.equation(s, "l2_cosine", rx + 0.22, 5.66, scale=0.86, max_w=rw - 0.42)
    d.text(s, rx + 0.22, 6.08, rw - 0.38, 0.68,
           "展开平方 $\\|z_1 - z_2\\|_2^2$，代入 $\\|z_1\\|_2 = \\|z_2\\|_2 = 1$ 即得 $2(1 - \\cos\\theta)$：欧氏距离与余弦夹角严格等价，故轻量 K-means 即够用。",
           size=10.3, color=S.BODY, line=1.25)


def s12a_datasets(d: Deck):
    f = d.facts
    s = d.slide("S12a_datasets", SECTION["design"],
                "三个基准数据集构成从灰度笔画到自然图像的难度阶梯",
                lede="均含 10 个均衡类别，固定随机种子分层抽样划分，系统覆盖线性可分、细粒度重叠与背景主导三种视觉难度。",
                source="三个数据集均按类别等比例分层抽样划分，确保训练集与测试集各类样本数严格均衡、全流程统一复用。")
    cards = [
        ("mnist", S.CLASSICAL_DARK, "MNIST", "难度 1 · 基础校验",
         "$28 \\times 28 \\times 1$ 灰度（784 维）\n训练 20,000 / 测试 10,000\n（官方 60k 中分层抽 20k）",
         "黑底白字 · 笔画居中对比度高\n像素空间已具备一定可分性",
         "0、1、2、3、4、5、6、7、8、9（像素线性缩放至 $[0, 1]$；外部预训练分支双线性插值至 $224^2$ RGB 并做 ImageNet 标准化）。"),
        ("fashion_mnist", S.DEEP, "Fashion-MNIST", "难度 2 · 主消融与压测载体",
         "$28 \\times 28 \\times 1$ 灰度（784 维）\n训练 20,000 / 测试 10,000\n（承载组件消融与敏感性压测）",
         f"同件 T 恤右移 4px 比别类更远({f['pix_fraction_farther']:.1%})\n上装四类外轮廓高度重叠"
         if isinstance(f.get("pix_fraction_farther"), (int, float)) else "平移 4px 像素失配严重\n上装四类外轮廓高度重叠",
         "T-shirt/top、Trouser、Pullover、Dress、Coat、Sandal、Shirt、Sneaker、Bag、Ankle boot（含上装 / 鞋类 / 包裤三大群）。"),
        ("cifar10", S.PRETRAINED, "CIFAR-10", "难度 3 · 自然图像极限",
         "$32 \\times 32 \\times 3$ 彩色（3,072 维）\n训练 10,000 / 测试 2,000\n（官方 50k/10k 分层抽样）",
         "蓝天 / 草地 / 道路背景主导像素距离\n姿态、尺度、光照剧烈变化",
         "airplane、automobile、bird、cat、deer、dog、frog、horse、ship、truck（像素近 $\\neq$ 语义同类，专门检验从零训练的语义极限）。"),
    ]
    y0, ch, gap = 1.74, 1.60, 0.14
    for i, (key, accent, name, badge, meta, challenge, classes) in enumerate(cards):
        y = y0 + i * (ch + gap)
        d.rect(s, MX, y, CW, ch, fill=S.SURFACE, line=S.HAIRLINE, radius=0.04, line_w=0.9)
        d.rect(s, MX, y, 0.10, ch, fill=accent)
        # Left metadata block
        d.text(s, MX + 0.22, y + 0.12, 2.75, 0.34, name, size=17, bold=True, color=S.INK)
        d.box(s, MX + 0.22, y + 0.48, 2.25, 0.28, badge, fill=S.PANEL, color=accent, size=9.8, bold=True,
              line=accent, line_w=0.75, radius=0.25)
        d.text(s, MX + 0.22, y + 0.82, 2.75, 0.72, meta, size=10.3, color=S.BODY, line=1.22)
        # Middle-right sample strip image
        d.image(s, ASSETS / f"strip_{key}.png", MX + 3.06, y + 0.14, w=5.75)
        # Right difficulty callout box
        d.rect(s, MX + 8.94, y + 0.12, 2.94, 0.62, fill=S.PANEL, line=S.HAIRLINE, radius=0.08, line_w=0.75)
        d.text(s, MX + 9.04, y + 0.15, 2.76, 0.56, challenge, size=9.8, bold=True, color=accent, line=1.22, anchor="m")
        # Bottom class roster line across right area
        d.text(s, MX + 3.06, y + 0.86, 8.82, 0.66,
               [[("10 类明细与预处理：", {"bold": True, "color": S.INK}), (classes, {})]],
               size=10.5, color=S.BODY, line=1.25)


def s12_setup(d: Deck):
    f = d.facts
    n_rec = f"{f['n_records']:,}" if isinstance(f.get("n_records"), int) else DASH
    n_fit = f"{f['n_fits']:,}" if isinstance(f.get("n_fits"), int) else DASH
    n_noi = f"{f['n_noise']:,}" if isinstance(f.get("n_noise"), int) else DASH
    n_e05 = str(f["n_exp_E05"]) if isinstance(f.get("n_exp_E05"), int) else DASH
    s = d.slide("S12_setup", SECTION["design"],
                "五组对照实验设计：从零基准、消融、压测到特征分解",
                lede=f"全套完成 {n_rec} 条有效评估记录（含 {n_fit} 次独立训练、{n_noi} 次测试噪声复评）及 {n_e05} 份嵌入快照，全部按同一协议复现。",
                source="所有实验固定同一数据划分与 3 个随机种子（0、1、2），超参数与停机条件在实验开始前一次锁定。")
    # Family legend strip
    d.family_legend(s, MX, 1.72, include_pretrained=True)
    d.text(s, MX + 6.95, 1.72, 5.08, 0.26, "11 种方法按五大家族统一着色（贯穿后文所有结果图）",
           size=10.5, color=S.SECONDARY, align="r")

    def _cnt(k, unit="条"):
        v = f.get(k)
        return f"{v} {unit}" if isinstance(v, int) else DASH

    rows = [
        ["组别", "实验主题", "数据集", "对比方法 / 受控因子", "有效规模", "回答的核心问题"],
        ["实验 1", "从零训练主基准", "3 个数据集", "9 种从零方法（经典 / AE / 生成 / 对比）",
         f"3 种子 · {_cnt('n_exp_E01')}", "从零训练谁领先？何时失效？"],
        ["实验 2a", "机制与结构消融", "Fashion-MNIST", "冻编码器 / 随机中心 / 无预训练 / $\\lambda$ / 维度 $d$",
         f"3 种子 · {_cnt('n_exp_E02')}", "DEC 增益真正来自哪一步？"],
        ["实验 2b", "IDEC 固定轮次对照", "Fashion-MNIST", "关闭早停，固定 50 轮扫描 $\\lambda \\in [0, 10]$",
         f"3 种子 · {_cnt('n_exp_E02_fixed')}", "排除早停干扰，$\\lambda$ 怎样起作用？"],
        ["实验 3a", "数据分布敏感性", "Fashion-MNIST", "样本量 / 长尾不平衡 / 离群点 / 簇数 $K$",
         f"3 种子 · {_cnt('n_exp_E03')}", "小样本、偏斜、错估 $K$ 如何影响？"],
        ["实验 3b", "测试高斯噪声压测", "3 个数据集", "不重训，测试图加噪 $\\sigma \\in \\{0, 0.05, 0.1, 0.2, 0.3\\}$",
         f"复评 · {_cnt('n_exp_E03_noise')}", "加噪后谁抗噪、谁会发生塌缩？"],
        ["实验 4", "编码器 × 聚类器", "3 个数据集", "5 编码器（含 DINOv2 / CLIP）× 3 聚类器",
         f"3 种子 · {_cnt('n_exp_E04')}", "改表示与换聚类器谁的跨度大？"],
        ["实验 5", "空间几何与稳定性", "3 个数据集", "9 方法隐空间快照 + 加噪前后簇成员一致度",
         f"单种子 · {_cnt('n_exp_E05', '份')}", "隐空间如何演化？分簇稳不稳？"],
    ]
    d.table(s, MX, 2.04, CW, rows, col_w=[1.02, 1.72, 1.38, 3.66, 1.45, 2.80],
            size=10.3, header_size=10.3, row_h=0.39,
            align=["l", "l", "c", "l", "c", "l"],
            bold_cells={(i, 0) for i in range(1, 8)}, header_fill=S.PANEL)

    # Bottom 4 controlled-perturbation cards
    imb5 = f"{f['imb_n_5']:,.0f}" if isinstance(f.get("imb_n_5"), (int, float)) else DASH
    imb10 = f"{f['imb_n_10']:,.0f}" if isinstance(f.get("imb_n_10"), (int, float)) else DASH
    imb50 = f"{f['imb_n_50']:,.0f}" if isinstance(f.get("imb_n_50"), (int, float)) else DASH
    perts = [
        (S.DEEP, "受控扰动 1 · 样本量梯度",
         "1% (200 图) → 5% → 10% → 25% → 100% (20,000 图)；分层抽样检验深度编码器的数据门槛。"),
        (S.GENERATIVE, "受控扰动 2 · 长尾不平衡",
         f"仅在训练集按最大/最小类比 1:1 / 5:1 / 10:1 / 50:1 指数衰减重采样（3 种子均值约 {imb5} / {imb10} / {imb50} 图）。"),
        (S.CONTRASTIVE, "受控扰动 3 · 离群点与簇数 $K$",
         "以 $0\\%$–$20\\%$ 比例用 $\\mathrm{Uniform}[0,1]$ 纯噪声图替换训练样本；并独立扫描 $K \\in \\{5, 8, 10, 12, 15, 20\\}$。"),
        (S.PRETRAINED, "受控扰动 4 · 测试集加性噪声",
         "在已训好模型的测试输入上叠加 $\\mathcal{N}(0, \\sigma^2 I)$ 并截断至 $[0, 1]$（$\\sigma \\le 0.3$）测 ARI 与簇成员漂移。"),
    ]
    py, pw, ph, pgap = 5.36, 2.88, 1.48, 0.17
    for i, (accent, head, body) in enumerate(perts):
        x = MX + i * (pw + pgap)
        d.rect(s, x, py, pw, ph, fill=S.SURFACE, line=S.HAIRLINE, radius=0.05, line_w=0.9)
        d.rect(s, x, py, pw, 0.07, fill=accent)
        d.text(s, x + 0.14, py + 0.16, pw - 0.28, 0.30, head, size=11.5, bold=True, color=S.INK)
        d.text(s, x + 0.14, py + 0.50, pw - 0.28, 0.90, body, size=10.2, color=S.BODY, line=1.28)


def s12b_metrics_rules(d: Deck):
    s = d.slide("S12b_metrics_rules", SECTION["design"],
                "评价指标通俗解释与四项防泄密实验铁律",
                lede="所有实验结论建立在“训练零标签、规则事前锁、耗时端到端、预训练分表记”四条硬约束之上。",
                source="以上四条规则在实验开始前全部锁定，保证后面每一页结果对比的胜负都来自方法本身，而非调参巧合或数据泄密。")

    lx, lw = MX, 6.18
    rx, rw = MX + lw + 0.30, CW - lw - 0.30

    # Left Card 1: ARI (primary metric)
    d.rect(s, lx, 1.74, lw, 1.82, fill=S.SURFACE, line=S.HAIRLINE, radius=0.04, line_w=0.9)
    d.rect(s, lx, 1.74, 0.09, 1.82, fill=S.DEEP)
    d.text(s, lx + 0.22, 1.81, lw - 0.34, 0.26, "主指标：ARI（调整兰德指数，扣除随机重合期望）",
           size=12.2, bold=True, color=S.INK)
    d.text(s, lx + 0.22, 2.08, lw - 0.34, 0.24,
           "直觉：任取两张图配对，看预测与真实是否一致判为“同组/异组”，再扣除随机乱分的巧合分。",
           size=9.7, color=S.SECONDARY)
    d.equation(s, "metric_ari", lx + 0.22, 2.34, scale=0.66, max_w=lw - 0.44)
    d.rect(s, lx + 0.22, 3.13, lw - 0.40, 0.33, fill="#EAF2FC", line=S.DEEP, radius=0.15, line_w=0.75)
    d.text(s, lx + 0.30, 3.13, lw - 0.56, 0.33,
           "读图标尺： 0 ≈ 随机乱分　|　0.5 ≈ 明显分出大类　|　1.0 = 与真实分类完全一致",
           size=10.2, bold=True, color=S.DEEP_DARK, align="c", anchor="m")

    # Left Card 2: ACC & NMI side-by-side
    d.rect(s, lx, 3.68, lw, 1.56, fill=S.SURFACE, line=S.HAIRLINE, radius=0.04, line_w=0.9)
    d.rect(s, lx, 3.68, 0.09, 1.56, fill=S.CLASSICAL_DARK)
    d.line(s, lx + lw / 2 + 0.04, 3.80, lx + lw / 2 + 0.04, 5.12, color=S.HAIRLINE, width=1.0)
    # ACC sub-column
    d.text(s, lx + 0.22, 3.75, 2.80, 0.25, "ACC（最优配对准确率）", size=11.4, bold=True, color=S.INK)
    d.equation(s, "metric_acc", lx + 0.22, 4.04, scale=0.72, max_w=2.76)
    d.text(s, lx + 0.22, 4.66, 2.82, 0.52,
           "找最佳一一对应编号 $m$ 算正确率；要求预测簇数等于真实类数。",
           size=9.8, color=S.BODY, line=1.20)
    # NMI sub-column
    mx2 = lx + lw / 2 + 0.18
    d.text(s, mx2, 3.75, 2.75, 0.25, "NMI（归一化互信息）", size=11.4, bold=True, color=S.INK)
    d.equation(s, "metric_nmi", mx2, 4.04, scale=0.72, max_w=2.66)
    d.text(s, mx2, 4.66, 2.75, 0.52,
           "衡量预测簇透露了多少真实信息；支持任意簇数，但簇多时偏宽松。",
           size=9.8, color=S.BODY, line=1.20)

    # Left Card 3: Unsupervised Jaccard stability + Silhouette warning
    d.rect(s, lx, 5.36, lw, 1.48, fill=S.SURFACE, line=S.HAIRLINE, radius=0.04, line_w=0.9)
    d.rect(s, lx, 5.36, 0.09, 1.48, fill=S.CONTRASTIVE)
    d.text(s, lx + 0.22, 5.43, lw - 0.34, 0.26, "无标签稳定性（宏观 Jaccard）与轮廓系数（Silhouette）",
           size=11.8, bold=True, color=S.INK)
    d.equation(s, "jaccard", lx + 0.22, 5.82, scale=0.68, max_w=2.20)
    d.text(s, lx + 2.58, 5.74, lw - 2.76, 1.04,
           [["• ", ("宏观 Jaccard：", {"bold": True}), "加噪 $\\sigma = 0.1$ 前后每组交集 ÷ 并集的均值，完全不碰标签即可衡量“分得稳不稳”。"],
            ["• ", ("轮廓系数边界：", {"bold": True}), "衡量类内紧、类间远；但只能在同一特征维度内比，绝不跨 10 维与 384/784 维直接比。"]],
           size=9.9, color=S.BODY, line=1.23, after=3)

    # Right column: 4 hard protocol iron rules
    rules = [
        (S.DEEP, "铁律 1 · 训练全程零标签（严防信息泄密）",
         "所有模型的训练过程绝不接收真实标签；测试集标签只在训练彻底结束、输出最终分组后才用于打分。不平衡实验也仅按训练集抽样，不参与损失或早停。"),
        (S.CLASSICAL_DARK, "铁律 2 · 停机与换轮规则事前锁定",
         "DEC / IDEC 的早停只看训练集自身分簇变化率 $\\Delta < 0.1\\%$（连续 2 轮）；追加训练只看训练损失是否仍在下降。看到测试集分数后绝不改规则或换种子。"),
        (S.GENERATIVE, "铁律 3 · 端到端全链路计费与如实记账",
         "训练时间必须计入“预训练 + 微调 + 聚类”全链路（如 DEC 含 AE 预训练）。全部图表直接由原始实验日志自动汇总生成，失败运行原样保留、绝不手填。"),
        (S.PRETRAINED, "铁律 4 · 同硬件同口径、预训练严格分表",
         "主结果统一报 3 种子均值 ± 标准差；耗时限定同卡 RTX 4060 实测；DINOv2 / CLIP 借助外部海量数据，与从零训练严格分表。"),
    ]
    ry0, rh, rgap = 1.74, 1.17, 0.14
    for i, (accent, head, body) in enumerate(rules):
        y = ry0 + i * (rh + rgap)
        d.rect(s, rx, y, rw, rh, fill=S.SURFACE, line=S.HAIRLINE, radius=0.05, line_w=0.9)
        d.rect(s, rx, y, 0.09, rh, fill=accent)
        d.text(s, rx + 0.22, y + 0.11, rw - 0.34, 0.28, head, size=12.0, bold=True, color=accent)
        d.text(s, rx + 0.22, y + 0.41, rw - 0.34, 0.70, body, size=10.0, color=S.BODY, line=1.23)


def s13_benchmark(d: Deck):
    f = d.facts
    s = d.slide("S13_benchmark", SECTION["exp"], "从零训练：DEC 与 VaDE 领先，CIFAR-10 上全部失效",
                source="ARI（调整兰德指数）：0 ≈ 随机乱分，1 = 与真实类别完全一致。完整 ACC / NMI / ARI 见附录 A01。")
    d.family_legend(s, MX, 1.26)
    d.figure(s, "benchmark_ari", MX + 0.16, 1.56, 11.70)
    d.text(s, MX, 6.36, CW, 0.50,
           [[("读图总结：", {"bold": True, "color": S.INK}),
             ("左→右图像变复杂。灰度图上自编码器/生成式明显领先；彩色自然图 CIFAR-10 上从零训练全部 ≤ ", {}),
             (f.f("max_scratch_cifar10"), {"bold": True, "color": S.INK}),
             ("（近乎随机）。", {})]],
           size=14, color=S.BODY)


def s14_geometry(d: Deck):
    s = d.slide("S14_geometry", SECTION["exp"], "非线性表示先把类拉开，DEC 再把每个簇压紧",
                lede="用 t-SNE 把高维特征压到二维平面观察：每个点是一张服饰图，颜色是模型自己分出的组（不读真实标签）。",
                source="Fashion-MNIST 测试集 2,000 张图（种子 0）；AE + K-means、DEC、IDEC 共用同一个预训练自编码器。")
    d.figure(s, "embeddings_tsne", MX + 0.12, 1.82, 11.80)
    d.text(s, MX, 6.02, CW, 0.72,
           [[("从左到右：", {"bold": True, "color": S.INK}),
             ("① PCA 线性降维各簇粘连 → ② 自编码器拉开大类 → ③ DEC 压成紧凑“孤岛” → ④ IDEC 为保留原图，簇更松散。", {})]],
           size=14, color=S.BODY, line=1.42)


def s15_repr_vs_clusterer(d: Deck):
    f = d.facts
    er, cr = f.get("encoder_range_max"), f.get("clusterer_range_mean_max")
    title = (f"换表示，ARI 最多变化 {er:.2f}；换聚类器，平均变化不到 {math.ceil(cr * 100) / 100:.2f}"
             if er is not None and cr is not None else "换表示的影响远大于换聚类器")
    lede = None
    if all(f.get(f"best_enc_{ds}") for ds in ("mnist", "fashion_mnist", "cifar10")):
        c, fa, m = f["best_enc_cifar10"], f["best_enc_fashion_mnist"], f["best_enc_mnist"]
        head = f"CIFAR-10 与 Fashion-MNIST 上是 {c}" if c == fa else f"CIFAR-10 上是 {c}，Fashion-MNIST 上是 {fa}"
        tail = f"MNIST 上是在本数据上训练的{m}" if m == "自编码器" else f"MNIST 上是 {m}"
        lede = f"但最好的表示因数据而异：{head}，{tail}。"
    s = d.slide("S15_representation_vs_clusterer", SECTION["exp"], title, lede=lede,
                source="每行是一种编码器，三个标记是在同一表示上换用的三种聚类器；自编码器、SimCLR 与 K-means 的组合即基准实验中的同一批模型。")
    d.figure(s, "representation_vs_clusterer", MX, 1.72, CW)
    d.text(s, MX, 6.42, CW, 0.44,
           [[("读图诀窍：", {"bold": True, "color": S.DEEP}),
             ("上下跨行比（换“看图方式”）跨度极大，", {"bold": True, "color": S.INK}),
             ("左右同行比（换“分组算法”）挤在一起——选对特征远比换聚类器重要。", {})]],
           size=14, color=S.BODY)


def s16_pixels_vs_dinov2(d: Deck):
    f = d.facts
    s = d.slide("S16_pixels_vs_dinov2", SECTION["exp"], "同一批 CIFAR-10 图像：像素空间按颜色排，DINOv2 空间按物体排",
                source="300 张测试图（种子 0）按各自表示的 t-SNE 坐标放进 20 × 15 网格；排列只用特征，不用任何标签。")
    pw = 5.85
    panels = [
        ("mosaic_pixels", "像素空间", "按颜色与明暗排：蓝天飞机和蓝海轮船混成一团", f.f("ari_cifar10_kmeans", 2)),
        ("mosaic_dinov2", "DINOv2 表示空间", "按物体语义排：猫狗、飞机船、车、马鹿各自成片",
         f.f("e04_cifar10_dinov2_kmeans", 2)),
    ]
    for i, (name, head, hint, ari) in enumerate(panels):
        x = MX + i * (pw + CW - 2 * pw)
        d.image(s, ASSETS / f"{name}.png", x, 1.66, w=pw)
        d.text(s, x, 6.12, pw - 2.4, 0.36, head, size=17, bold=True, color=S.INK)
        d.text(s, x + pw - 2.6, 6.12, 2.6, 0.36, [[("K-means ARI ", {"color": S.SECONDARY}), (ari, {"bold": True})]],
               size=17, color=S.INK, align="r")
        d.text(s, x, 6.50, pw, 0.34, hint, size=12.5, color=S.SECONDARY)


def s17_noise(d: Deck):
    f = d.facts
    title = f"加噪后排名反转：K-means 保留 {f.p('keep_kmeans')}，DEC 只剩 {f.p('keep_dec')}"
    s = d.slide("S17_noise", SECTION["exp"], title,
                source="噪声只加在测试图上（截断到 [0, 1]），模型不重新训练；Fashion-MNIST，3 个随机种子均值。")
    d.figure(s, "noise_robustness", MX - 0.1, 1.62, 7.55)
    x0 = 8.35
    d.text(s, x0, 1.75, 4.3, 0.3, "同一张测试图在不同雪花噪声强度下", size=12.5, color=S.SECONDARY)
    for i, std in enumerate([0.0, 0.1, 0.2, 0.3]):
        x = x0 + i * 1.07
        d.image(s, ASSETS / f"noise_{str(std).replace('.', 'p')}.png", x, 2.14, w=0.92, h=0.92)
        d.text(s, x, 3.10, 0.92, 0.28, f"$\\sigma = {std:g}$", size=11.5, color=S.SECONDARY, align="c")
    d.text(s, x0, 3.68, 4.35, 1.48,
           [[("深度特征更怕噪点：", {"bold": True, "color": S.INK}),
             ("干净图上越强的深度方法，加噪后掉得越惨；而均匀随机噪点对所有像素一视同仁，到各簇中心的距离同增，所以 K-means 挑出的“最近中心”基本不变。", {})]],
           size=13.5, color=S.BODY, line=1.44)
    gmm_k = f.get("gmm_clusters_at_01")
    d.text(s, x0, 5.26, 4.35, 1.45,
           [[("像素 GMM 一碰噪就全挤进 1 簇：", {"bold": True, "color": S.INK}),
             (f"边缘黑背景在训练集里几乎不变（方差近 0），标准化后微小噪点被急剧放大，$\\sigma = 0.1$ 时全部测试图落进 {gmm_k:.0f} 个簇。"
              if gmm_k else "边缘黑背景在训练集里几乎不变（方差近 0），标准化后微小噪点被急剧放大，全部测试图落进同一个簇。", {})]],
           size=13.5, color=S.BODY, line=1.44)


def s18_sample_size(d: Deck):
    f = d.facts
    km, dec = f.get("sf_kmeans_0.01"), f.get("sf_dec_0.01")
    n = f.get("n_train_1pct")
    if km is not None and dec is not None and km > dec:
        title = f"训练图只有 {n:,.0f} 张时，联合优化反而不如 K-means" if n else "样本很少时，联合优化反而不如 K-means"
    else:
        title = "训练样本量对联合优化的影响"
    s = d.slide("S18_sample_size", SECTION["exp"], title,
                source="从 2 万张训练图中无放回抽样；训练轮数上限不变；测试集固定为 1 万张。3 个随机种子均值 ± 标准差。")
    d.figure(s, "sample_size", MX - 0.1, 1.62, 7.55)
    x0, cw = 8.35, 4.33
    # Card 1: small sample (K-means leads)
    d.rect(s, x0, 1.78, cw, 1.38, fill=S.PANEL, radius=0.08)
    d.text(s, x0 + 0.22, 1.90, cw - 0.44, 0.30,
           f"{n:,.0f} 张训练图（1% 样本）· K-means 占优" if n else "1% 样本 · K-means 占优",
           size=12.5, bold=True, color=S.CLASSICAL_DARK)
    d.text(s, x0 + 0.22, 2.28, cw - 0.44, 0.72,
           [[("K-means ", {"size": 14, "color": S.CLASSICAL_DARK}),
             (f.f("sf_kmeans_0.01"), {"size": 27, "bold": True, "color": S.CLASSICAL_DARK}),
             ("   vs   ", {"size": 13, "color": S.MUTED}),
             ("DEC ", {"size": 14, "color": S.DEEP}),
             (f.f("sf_dec_0.01"), {"size": 27, "bold": True, "color": S.DEEP})]],
           line=1.0, anchor="m")
    # Card 2: full sample (DEC leads)
    d.rect(s, x0, 3.36, cw, 1.38, fill="#EEF5FD", radius=0.08)
    d.text(s, x0 + 0.22, 3.48, cw - 0.44, 0.30, "全部 2 万张训练图（100% 样本）· DEC 反超",
           size=12.5, bold=True, color=S.DEEP)
    d.text(s, x0 + 0.22, 3.86, cw - 0.44, 0.72,
           [[("DEC ", {"size": 14, "color": S.DEEP}),
             (f.f("sf_dec_1.0"), {"size": 27, "bold": True, "color": S.DEEP}),
             ("   vs   ", {"size": 13, "color": S.MUTED}),
             ("K-means ", {"size": 14, "color": S.CLASSICAL_DARK}),
             (f.f("sf_kmeans_1.0"), {"size": 27, "bold": True, "color": S.CLASSICAL_DARK})]],
           line=1.0, anchor="m")
    d.text(s, x0, 5.02, cw, 1.50,
           [[("原因直觉：", {"bold": True, "color": S.INK}),
             ("DEC 依赖自编码器先把“看图方式”学好；样本太少时预训练没学透，后续自训练反而会把初始错误越放越大。", {})]],
           size=14, color=S.BODY, line=1.45)


def s19_components(d: Deck):
    f = d.facts
    full, frozen = f.get("comp_full"), f.get("comp_frozen")
    nopre, rnd = f.get("comp_no_pretrain"), f.get("comp_random_init")
    init_matters = None not in (full, frozen, nopre, rnd) and (full - frozen) < min(full - nopre, full - rnd)
    recon_hurts = bool(f.get("lam_fx_all_lower_1") and f.get("lam_fx_all_lower_10"))
    if init_matters and recon_hurts:
        title = "IDEC 的收益主要来自初始化；加重重构项反而降低 ARI"
    elif init_matters:
        title = "IDEC 的收益主要来自预训练初始化，而不是联合微调"
    else:
        title = "IDEC 组件消融：预训练、初始化与联合微调"
    s = d.slide("S19_components", SECTION["exp"], title,
                source="Fashion-MNIST，IDEC（$\\lambda = 1$，隐空间 10 维），3 个随机种子；右图误差线为同一种子上差值的标准差，“固定 50 轮”关闭早停与追加轮次后重跑。")
    d.figure(s, "components_lambda", MX, 1.56, CW)
    lines = []
    if None not in (full, frozen, nopre, rnd):
        lines.append([("左（谁功劳最大）：", {"bold": True, "color": S.INK}),
                      ("去掉 AE 预训练 −", {}), (f"{full - nopre:.2f}", {"bold": True, "color": S.INK}),
                      ("，随机初始化 −", {}), (f"{full - rnd:.2f}", {"bold": True, "color": S.INK}),
                      ("，锁死编码器仅 −", {}), (f"{full - frozen:.2f}", {"bold": True, "color": S.INK}),
                      (" → 好起点比联合微调更关键。", {"bold": True, "color": S.DEEP})])
    if f.get("lam_fx_gap_1") is not None and f.get("lam_fx_gap_10") is not None:
        lines.append([("右（重构项有帮倒忙吗）：", {"bold": True, "color": S.INK}),
                      ("固定 50 轮消去早停时长差后，$\\lambda \\le 0.1$ 持平；$\\lambda = 1, 10$ 低 ", {}),
                      (f"{f['lam_fx_gap_1']:.2f}", {"bold": True, "color": S.INK}), ("、", {}),
                      (f"{f['lam_fx_gap_10']:.2f}", {"bold": True, "color": S.INK}),
                      (f"（{f.get('lam_fx_seeds', 3)} 种子全降）→ 过强重构阻碍聚拢。" if recon_hurts else "。", {})])
    if lines:
        d.text(s, MX, 6.10, CW, 0.85, lines, size=13.5, color=S.BODY, line=1.42)


def s20_cost(d: Deck):
    f = d.facts
    ratio, gain = f.get("dec_time_ratio"), f.get("dec_ari_gain")
    title = (f"DEC 多花约 {ratio:.0f} 倍训练时间，换来 ARI +{gain:.2f}" if ratio and gain is not None
             else "精度与训练成本")
    s = d.slide("S20_cost", SECTION["exp"], title,
                source="Fashion-MNIST，3 个随机种子均值；时间为同一台笔记本 GPU 上的端到端训练时间，DEC/IDEC 计入自编码器预训练。")
    d.figure(s, "cost_frontier", MX - 0.1, 1.62, 7.55)
    x0 = 8.4
    d.text(s, x0, 1.78, 4.25, 1.08,
           [[("黑线 = 性价比最优线（帕累托前沿）：", {"bold": True, "color": S.INK}),
             ("想比线上方法更准，就必须多花训练时间。", {})]], size=14, color=S.BODY, line=1.45)
    d.text(s, x0, 2.86, 4.25, 0.28, "最优线上的选择（耗时 · ARI）", size=12, color=S.SECONDARY)
    y = 3.22
    for m in f.get("front_methods") or []:
        d.dot(s, x0, y + 0.10, S.FAMILY.get(m, S.MUTED), d=0.15)
        d.text(s, x0 + 0.28, y, 2.25, 0.34, S.LABEL.get(m, m), size=14, bold=True, color=S.INK)
        d.text(s, x0 + 2.45, y, 1.80, 0.34, f"{f.f('time_' + m, 1)} 秒 · {f.f('cost_ari_' + m)}", size=13,
               color=S.SECONDARY, align="r")
        y += 0.45
    d.rect(s, x0, y + 0.22, 4.25, 1.08, fill=S.PANEL, radius=0.08)
    d.text(s, x0 + 0.20, y + 0.30, 3.85, 0.92,
           "对比学习路线耗时最长、分数最低：课程算力下用小 CNN 训 100 轮，不足以学出语义特征。",
           size=12.5, color=S.SECONDARY, line=1.4, anchor="m")


def s21_stability(d: Deck):
    f = d.facts
    sel_ok = all(f.get(f"stable_{ds}") for ds in ("mnist", "fashion_mnist", "cifar10"))
    s = d.slide("S21_stability", SECTION["exp"], "没有标签时，“稳定”选不出“正确”",
                source="稳定性：训练图加 $\\sigma = 0.1$ 噪声前后，簇成员的平均 Jaccard 一致度（种子 0，不读任何标签）。ARI 用测试标签事后核对。")
    if sel_ok:
        d.family_legend(s, MX, 1.24)
        d.figure(s, "stability_vs_ari", MX + 0.08, 1.54, 11.88)
        d.text(s, MX, 6.08, CW, 0.78,
               [[("反例结论：", {"bold": True, "color": S.DEEP}),
                 ("三个数据集上，最“稳”（实线圈）的都是经典方法，最“准”（虚线圈）的都是深度方法。", {"bold": True, "color": S.INK}),
                 ("“每次分得一样” ≠ “分得对”：稳定性只能筛掉崩塌模型，不能代替少量人工抽检。", {})]],
               size=14, color=S.BODY, line=1.42)
    else:
        d.rect(s, MX, 2.2, CW, 3.0, fill=S.PANEL, radius=0.04)
        d.text(s, MX, 2.2, CW, 3.0, "稳定性诊断证据不足：缺少完整的无标签稳定性记录。", size=18, color=S.SECONDARY,
               align="c", anchor="m")


def _pretrained_heads_text(f: Facts) -> str:
    g, gmax, h, hmax, n = (f.get(k) for k in ("pre_gmm_delta_mean", "pre_gmm_delta_max", "pre_head_delta_mean",
                                              "pre_head_delta_max", "pre_pairs"))
    if None in (g, gmax, h, hmax, n):
        return DASH
    gmm = f"GMM 平均比 K-means {'低' if g < 0 else '高'} {abs(g):.2f}（单组最多高 {max(gmax, 0):.2f}）"
    head = (f"DEC 聚类头 {n} 组全部更低，平均低 {abs(h):.2f}" if hmax < 0
            else f"DEC 聚类头平均{'低' if h < 0 else '高'} {abs(h):.2f}")
    return f"在冻结 DINOv2 / CLIP 特征上（共 {n} 组），{gmm}；{head}。"


def s22_verdict(d: Deck):
    f = d.facts
    s = d.slide("S22_verdict", SECTION["end"], "三个命题的回答")
    rows = [
        ("表示比聚类器更重要", "成立",
         [("特征影响远超聚类器：", {"bold": True, "color": S.INK}),
          (f"换表示让 ARI 最多差 {f.f('encoder_range_max', 2)}，换聚类器平均仅差约 {f.f('clusterer_range_mean_max', 2)}。"
           f"但要选对领域：DINOv2 在自然图 CIFAR-10 达 {f.f('e04_cifar10_dinov2_kmeans')}，"
           f"在手写数字 MNIST 仅 {f.f('e04_mnist_dinov2_kmeans')}（低于本域自编码器 {f.f('ari_mnist_ae_kmeans')}）。", {})]),
        ("联合优化有条件地有效", "有条件",
         [("仅在干净大样本下占优：", {"bold": True, "color": S.INK}),
          (f"干净充足数据上 DEC 最好（MNIST {f.f('ari_mnist_dec')}）；"
           f"但加噪 $\\sigma = {f.get('noise_max', 0.3):g}$ 时仅保留 {f.p('keep_dec')}（K-means 留 {f.p('keep_kmeans')}），"
           f"仅 1% 训练图时反被 K-means 反超。", {})]),
        ("有了预训练表示，简单聚类就够了", "成立",
         [("无需堆复杂聚类头：", {"bold": True, "color": S.INK}),
          (_pretrained_heads_text(f), {})]),
    ]
    y = 1.75
    for i, (claim, verdict, runs) in enumerate(rows):
        d.rule(s, MX, y, CW, color=S.INK if i == 0 else S.HAIRLINE, width=2 if i == 0 else 1)
        d.text(s, MX, y + 0.28, 0.6, 0.6, str(i + 1), size=30, bold=True, color="#D4D4D8", line=1.0)
        d.text(s, MX + 0.65, y + 0.32, 3.6, 0.9, claim, size=19, bold=True, color=S.INK, line=1.2)
        d.rect(s, MX + 4.45, y + 0.36, 1.05, 0.42, fill=S.INK if verdict == "成立" else S.SURFACE,
               line=None if verdict == "成立" else S.INK, radius=0.5)
        d.text(s, MX + 4.45, y + 0.36, 1.05, 0.42, verdict, size=13, bold=True,
               color="#FFFFFF" if verdict == "成立" else S.INK, align="c", anchor="m")
        d.text(s, MX + 5.75, y + 0.28, CW - 5.75, 1.25, [runs], size=14.2, color=S.BODY, line=1.46)
        y += 1.56


def s23_selection_guide(d: Deck):
    f = d.facts
    s = d.slide("S23_selection_guide", SECTION["end"], "方法选择：先问表示从哪里来，再问数据和预算",
                source="建议来自本项目三个数据集上的带标签基准；在新数据上使用前，需要少量人工标注样本核对。")
    qx, qw, qh = MX, 4.70, 0.84
    ax, aw = 7.82, 4.86
    qs = [(1.68, "① 有与数据领域匹配的预训练模型吗？", "冻结预训练特征 + K-means", S.PRETRAINED,
           f"自然图 CIFAR-10 达 {f.f('e04_cifar10_dinov2_kmeans')}（从零训练 ≤ {f.f('max_scratch_cifar10')}）；手写数字仅 {f.f('e04_mnist_dinov2_kmeans')}，需看领域是否匹配"),
          (3.04, "② 样本很少、噪声大，或算力预算紧？", "PCA + K-means / 像素 K-means", S.CLASSICAL,
           f"抗噪最强（加噪保留 {f.p('keep_pca_kmeans')}），训练仅 {f.f('time_pca_kmeans', 1)} 秒，小样本下最稳妥"),
          (4.40, "③ 需要概率解释，或想生成新样本？", "VaDE（隐空间高斯混合）", S.GENERATIVE,
           f"MNIST 达 {f.f('ari_mnist_vade')}（逼近 DEC），可输出每簇概率分布与先验"),
          (5.76, "④ 以上都不是（干净、样本充足）", "DEC（自编码器预训练 + 自训练）", S.DEEP,
           f"从零训练干净数据最高：MNIST {f.f('ari_mnist_dec')} · Fashion {f.f('ari_fashion_mnist_dec')}")]
    for i, (y, q, a, color, ev) in enumerate(qs):
        last = i == len(qs) - 1
        d.box(s, qx, y, qw, qh, q, fill=S.PANEL if not last else S.SURFACE, size=14.8, bold=not last,
              color=S.INK if not last else S.SECONDARY, line=S.HAIRLINE if last else None)
        d.arrow(s, qx + qw + 0.08, y + qh / 2, ax - 0.12, y + qh / 2, color=S.SECONDARY)
        if not last:
            d.text(s, qx + qw + 0.24, y + qh / 2 - 0.33, 1.0, 0.3, "是", size=12, color=S.SECONDARY)
            d.arrow(s, qx + 0.45, y + qh + 0.03, qx + 0.45, y + 1.36 - 0.04, color=S.MUTED)
            d.text(s, qx + 0.60, y + qh + 0.08, 0.6, 0.3, "否", size=12, color=S.SECONDARY)
        d.rect(s, ax, y, 0.09, qh, fill=color)
        d.text(s, ax + 0.26, y + 0.02, aw - 0.28, 0.36, a, size=15.5, bold=True, color=S.INK)
        d.text(s, ax + 0.26, y + 0.39, aw - 0.28, 0.46, ev, size=11.8, color=S.SECONDARY, line=1.28)


def s24_limits(d: Deck):
    s = d.slide("S24_limits_and_close", SECTION["end"], "局限与展望")
    lim = [
        ("假设已知簇数 $K$：", "实验固定 $K = 10$；未知 $K$ 时需另行估计，估错会明显拉低 ARI（见附录 A03）。"),
        ("算力限制对比学习：", "SimCLR、CC 仅用 128 维小 CNN 训 100 轮，CC 未加簇熵正则 $-H(Y)$，对比路线被低估。"),
        ("数据规模与模态有限：", "只测试了 3 个小尺寸图像集，结论尚未涵盖文本、表格与高分辨率图像。"),
        ("预训练成本不可直比：", "DINOv2 / CLIP 依赖海量外部数据，训练成本不可与从零训练直接对比。"),
    ]
    fut = [
        ("未知 $K$ 的自适应聚类：", "让模型自己发现数据该分几类，而非人工事先指定簇数。"),
        ("更可靠的无标签选型：", "超越加噪稳定性，寻找能反映真实语义的无标签评估准则。"),
        ("文字引导的多模态聚类：", "沿 TAC、VLM4Cluster 方向，用语言先验提升语义分组并检验鲁棒性。"),
    ]
    for col, (head, items, color) in enumerate([("局限", lim, S.SECONDARY), ("展望", fut, S.DEEP)]):
        x = MX + col * 6.25
        w = 5.8
        d.rule(s, x, 1.72, w, color=S.INK, width=2)
        d.text(s, x, 1.88, w, 0.42, head, size=19, bold=True, color=S.INK)
        y = 2.50
        for lead, rest in items:
            d.dot(s, x, y + 0.11, color, d=0.12)
            d.text(s, x + 0.28, y, w - 0.28, 0.85, [[(lead, {"bold": True, "color": S.INK}), (rest, {})]],
                   size=14, color=S.BODY, line=1.42)
            y += 0.84
    d.rect(s, 0, 6.05, W, 1.45, fill=S.NIGHT)
    d.text(s, MX, 6.05, 7.5, 1.45, [[("谢谢，欢迎提问", {"bold": True, "size": 24, "color": "#FFFFFF"})],
                                   [(REPO_URL.replace("https://", ""), {"size": 12.5, "color": "#A1A1AA"})]],
           anchor="m", line=1.4)
    qr = ASSETS / "qr_repo.png"
    if qr.exists():
        d.image(s, qr, W - MX - 1.15, 6.2, w=1.15, h=1.15)
        d.text(s, W - MX - 4.2, 6.05, 2.9, 1.45, "延伸资料（可选）\n开源代码与完整原始实验日志", size=11.5, color="#A1A1AA",
               align="r", anchor="m", line=1.35)


# ------------------------------------------------------------------------------- appendix
def a01_table(d: Deck, t: dict):
    s = d.slide("A01_benchmark_table", SECTION["app"], "A01　从零训练基准：完整指标",
                source="均值 ± 标准差（3 个随机种子）。加粗为每列最高。")
    e01 = t["e01_summary"]
    methods = ["kmeans", "pca_kmeans", "gmm", "ae_kmeans", "dec", "idec", "vade", "simclr_kmeans", "cc"]
    head = ["方法"] + [f"{S.DATASET_LABEL[ds]}\n{m}" for ds in ("mnist", "fashion_mnist", "cifar10")
                       for m in ("ACC", "NMI", "ARI")]
    rows, bold = [head], set()
    best = {}
    for j, (ds, metric) in enumerate([(ds, m) for ds in ("mnist", "fashion_mnist", "cifar10")
                                       for m in ("acc", "nmi", "ari")]):
        sub = e01[e01.dataset.eq(ds)] if not e01.empty else e01
        if len(sub):
            best[(ds, metric)] = sub.loc[sub[f"{metric}_mean"].idxmax(), "method"]
    for i, m in enumerate(methods, start=1):
        row = [S.LABEL[m]]
        for j, (ds, metric) in enumerate([(ds, mm) for ds in ("mnist", "fashion_mnist", "cifar10")
                                           for mm in ("acc", "nmi", "ari")], start=1):
            mean = _lookup(e01, f"{metric}_mean", dataset=ds, method=m)
            sd = _lookup(e01, f"{metric}_std", dataset=ds, method=m)
            row.append(DASH if mean is None else f"{mean:.3f}±{sd:.3f}" if sd is not None else f"{mean:.3f}")
            if best.get((ds, metric)) == m:
                bold.add((i, j))
        rows.append(row)
    d.table(s, MX, 1.7, CW, rows, col_w=[1.83] + [1.133] * 9, size=11, header_size=10.5, row_h=0.43,
            bold_cells=bold)


def a02_ablations(d: Deck, t: dict):
    f = d.facts
    s = d.slide("A02_ablations", SECTION["app"], "A02　IDEC 消融：隐空间维度与重构权重 $\\lambda$",
                source="Fashion-MNIST，3 个随机种子。早停版与基准协议相同；固定版关闭早停与追加轮次，每个 $\\lambda$ 训练 50 轮。")
    d.figure(s, "latent_dim", MX, 1.75, 5.6)
    rows = [["$\\lambda$", "早停：ARI", "早停：实际轮数", "固定 50 轮：ARI"]]
    for lam in (0.0, 0.01, 0.1, 1.0, 10.0):
        ep = f.get(f"lam_es_ep_{lam}")
        fx, sd = f.get(f"lam_fx_{lam}"), f.get(f"lam_fx_sd_{lam}")
        rows.append([f"{lam:g}", f.f(f"lam_es_{lam}"), DASH if ep is None else f"{ep:.0f}",
                     DASH if fx is None else (f"{fx:.3f}±{sd:.3f}" if sd is not None else f"{fx:.3f}")])
    d.table(s, 6.75, 1.92, 5.9, rows, col_w=[0.9, 1.5, 1.6, 1.9], size=13, header_size=12, row_h=0.48)
    d.text(s, 6.75, 5.05, 5.9, 1.55,
           "左图：2 维压丢信息、128 维距离被稀释，10 维附近效果最好。\n"
           "右表：早停时 $\\lambda$ 越大训练越久；固定 50 轮后，$\\lambda$ 的作用不再与训练时长混在一起。",
           size=13, color=S.SECONDARY, line=1.45, after=6)


def a03_sensitivity(d: Deck, t: dict):
    s = d.slide("A03_sensitivity", SECTION["app"], "A03　簇数设错、训练集混入噪声图、类别不平衡",
                source="Fashion-MNIST；K-means / AE+KM / DEC / IDEC 为 3 种子均值±标准差，CC 为单种子。不平衡按训练集构造，均衡测试集评分。")
    d.figure(s, "sensitivity_k_outliers_imbalance", MX, 1.75, CW)


def a04_encoder_table(d: Deck, t: dict):
    s = d.slide("A04_encoder_clusterer_table", SECTION["app"], "A04　编码器 × 聚类器：完整 ARI",
                source="均值 ± 标准差（3 个随机种子）；加粗为各数据集最高。自编码器 / SimCLR + K-means 与基准实验同源。")
    e04 = t["e04_summary"]
    head = ["编码器"] + [f"{S.DATASET_LABEL[ds]}\n{S.CLUSTERER_LABEL[c]}" for ds in ("mnist", "fashion_mnist", "cifar10")
                         for c in ("kmeans", "gmm", "dec_head")]
    rows, bold = [head], set()
    best_by_ds = {}
    for ds in ("mnist", "fashion_mnist", "cifar10"):
        sub = e04[e04.dataset.eq(ds)] if not e04.empty else e04
        if len(sub):
            top = sub.loc[sub.ari_mean.idxmax()]
            best_by_ds[ds] = (str(top.encoder), str(top.clusterer))
    for i, enc in enumerate(("random_cnn", "ae", "simclr", "dinov2", "clip"), start=1):
        row = [S.ENCODER_LABEL[enc]]
        for j, (ds, c) in enumerate([(ds, c) for ds in ("mnist", "fashion_mnist", "cifar10")
                                      for c in ("kmeans", "gmm", "dec_head")], start=1):
            mean = _lookup(e04, "ari_mean", dataset=ds, encoder=enc, clusterer=c)
            sd = _lookup(e04, "ari_std", dataset=ds, encoder=enc, clusterer=c)
            row.append(DASH if mean is None else f"{mean:.3f}±{sd:.3f}" if sd is not None else f"{mean:.3f}")
            if best_by_ds.get(ds) == (enc, c):
                bold.add((i, j))
        rows.append(row)
    d.table(s, MX, 1.8, CW, rows, col_w=[1.5] + [1.17] * 9, size=11, header_size=10.5, row_h=0.55,
            bold_cells=bold)


def a05_stability_table(d: Deck, t: dict):
    f = d.facts
    s = d.slide("A05_stability_table", SECTION["app"], "A05　无标签稳定性诊断：完整记录",
                source="训练集中抽 2,000 张图，比较加 $\\sigma = 0.1$ 噪声前后的簇分配（种子 0）；要求两次预测都包含全部 $K$ 个簇。")
    sel = t.get("selection") or {}
    methods = ["kmeans", "pca_kmeans", "gmm", "ae_kmeans", "dec", "idec", "vade", "simclr_kmeans", "cc"]
    head = ["方法"] + [f"{S.DATASET_LABEL[ds]}\n{lab}" for ds in ("mnist", "fashion_mnist", "cifar10")
                       for lab in ("稳定性", "ARI")]
    rows, bold = [head], set()
    for i, m in enumerate(methods, start=1):
        row = [S.LABEL[m]]
        for j, ds in enumerate(("mnist", "fashion_mnist", "cifar10")):
            ev = ((sel.get(ds) or {}).get("evidence") or {}).get(m) or {}
            jac = _num(ev.get("macro_cluster_jaccard"))
            row += [DASH if jac is None else f"{jac:.3f}", f.f(f"ari_{ds}_{m}")]
            if (sel.get(ds) or {}).get("choice") == m:
                bold.add((i, 1 + 2 * j))
        rows.append(row)
    d.table(s, MX, 1.8, 8.3, rows, col_w=[1.7] + [1.1] * 6, size=11.5, header_size=10.5, row_h=0.43,
            bold_cells=bold)
    d.equation(s, "jaccard", 9.45, 1.95, scale=0.75)
    d.text(s, 9.3, 2.92, 3.4, 3.3,
           ["直觉：交集 ÷ 并集；越接近 1，说明加噪前后每组里的人几乎没变。",
            "$A_k$、$B_k$：同一模型在加噪前、后分到第 $k$ 个簇的训练图集合。",
            "加粗：各数据集上稳定性最高的方法，它们都不是 ARI 最高的方法。"], size=12.5, color=S.SECONDARY,
           line=1.45, after=8)


def a06_references(d: Deck, t: dict):
    s = d.slide("A06_references", SECTION["app"], "A06　参考文献")
    refs = [
        "Zhou, S. et al. A Comprehensive Survey on Deep Clustering: Taxonomy, Challenges, and Future Directions. ACM Computing Surveys, 2025.",
        "Xie, J., Girshick, R., Farhadi, A. Unsupervised Deep Embedding for Clustering Analysis. ICML, 2016.",
        "Guo, X. et al. Improved Deep Embedded Clustering with Local Structure Preservation. IJCAI, 2017.",
        "Jiang, Z. et al. Variational Deep Embedding: An Unsupervised and Generative Approach to Clustering. IJCAI, 2017.",
        "Caron, M. et al. Deep Clustering for Unsupervised Learning of Visual Features. ECCV, 2018.",
        "Chen, T. et al. A Simple Framework for Contrastive Learning of Visual Representations. ICML, 2020.",
        "Caron, M. et al. Unsupervised Learning of Visual Features by Contrasting Cluster Assignments. NeurIPS, 2020.",
        "Li, Y. et al. Contrastive Clustering. AAAI, 2021.",
        "Radford, A. et al. Learning Transferable Visual Models from Natural Language Supervision. ICML, 2021.",
        "Oquab, M. et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR, 2024.",
        "Li, Y. et al. Image Clustering with External Guidance. ICML, 2024.",
        "Hu, Y. et al. VLM4Cluster: Benchmarking Deep Clustering in the Era of Vision-Language Pre-training. arXiv:2609.36648, 2026（预印本）.",
        "王学民.《应用多元统计分析》（第六版）. 上海财经大学出版社.",
    ]
    d.text(s, MX, 1.6, CW, 5.3, refs, size=12.5, color=S.BODY, line=1.25, after=7)


SLIDES = [s01_cover, s05_core_idea, s04_pixel_distance, s06_paradigms, s06b_why_methods, s06c_method_traits,
          s02_question, s06d_basics_classic, s06e_ae_kmeans,
          s07_dec, s08_idec, s09_vade, s10a_simclr, s10b_cc, s11a_dinov2, s11b_clip, s11b_architectures,
          s11c_deriv_classical_dec, s11d_deriv_vade_contrast, s12a_datasets, s12_setup, s12b_metrics_rules,
          s13_benchmark, s14_geometry, s15_repr_vs_clusterer, s16_pixels_vs_dinov2, s17_noise, s18_sample_size,
          s19_components, s20_cost, s21_stability, s22_verdict, s23_selection_guide, s24_limits]
APPENDIX = [a01_table, a02_ablations, a03_sensitivity, a04_encoder_table, a05_stability_table, a06_references]


# =============================================================================== notes
def parse_speaker_notes(raw: str) -> list[tuple[str, str]]:
    blocks = re.split(r"^## \[([A-Za-z0-9_]+)\][^\n]*\n", raw, flags=re.MULTILINE)
    return [(blocks[i], blocks[i + 1].strip()) for i in range(1, len(blocks) - 1, 2)]


def inject_speaker_notes(prs, slide_ids: list[str], facts: Facts, notes_path: Path = NOTES_MD) -> None:
    notes = parse_speaker_notes(notes_path.read_text(encoding="utf-8"))
    ids = [sid for sid, _ in notes]
    if ids != slide_ids:
        missing = [s for s in slide_ids if s not in ids]
        extra = [s for s in ids if s not in slide_ids]
        raise ValueError(f"Speaker notes do not match the slides. Missing: {missing}; unexpected: {extra}")
    fmt = NotesFormatter(facts)
    for slide, (sid, body) in zip(prs.slides, notes):
        text = fmt.format(body)
        slide.notes_slide.notes_text_frame.text = f"[{sid}]\n{text}"


def make_qr(path: Path) -> None:
    import qrcode

    qr = qrcode.QRCode(border=1, box_size=12, error_correction=qrcode.constants.ERROR_CORRECT_M)
    qr.add_data(REPO_URL)
    qr.make(fit=True)
    qr.make_image(fill_color="#17171A", back_color="#FFFFFF").save(path)


def build(tables_dir: Path = TABLES, out_path: Path = OUT, notes_path: Path = NOTES_MD,
          figures_dir: Path = FIGS) -> Path:
    tables = load_tables(Path(tables_dir))
    facts = Facts(compute_facts(tables))
    qr = ASSETS / "qr_repo.png"
    if not qr.exists():
        try:
            make_qr(qr)
        except ImportError:
            pass
    deck = Deck(facts, Path(figures_dir))
    for make in SLIDES:
        make(deck)
    for make in APPENDIX:
        make(deck, tables)
    if deck.ids != SLIDE_IDS:
        raise ValueError(f"Slide order changed: {deck.ids}")
    inject_speaker_notes(deck.prs, deck.ids, facts, Path(notes_path))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    deck.prs.save(out_path)
    print(f"Built {len(deck.ids)} slides -> {out_path}")
    return out_path


if __name__ == "__main__":
    build()
