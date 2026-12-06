"""Build the literature review deck in the style of the main (editorial) website, docs/index.html.

Cover (modelled on templates/MIS_intro_presentation.pptx), then one slide per paper in talk order:
P6 Concept-SAE -> P1 Event-grounded SAEs -> P4 Sparse Feature Circuits -> P7 Aircraft SAE -> P10 Universal SAEs.
Paper numbers follow the website.

Fonts are the website's: Bebas Neue, Newsreader, Plus Jakarta Sans, JetBrains Mono (Google Fonts, OFL).
They must be installed on the machine that shows the deck, or PowerPoint substitutes other fonts.

Run from the repository root:  python report/seminar/build_literature_deck.py   (needs python-pptx and Pillow)
Output: templates/MIS_literature_review.pptx, published to the website's Slides section on deploy.
"""
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "templates" / "MIS_literature_review.pptx"
LOGO = ROOT / "docs" / "assets" / "branding" / "mis-logo-light.png"

# ---------- editorial website palette ("shio" colours) and fonts ----------
SAND, IVORY, CHARCOAL, INDIGO = "E8DFD0", "F3EEE4", "292D30", "182C46"
VERMILLION, SEAGLASS = "D75C43", "A8C7CC"
RULE = "B8B3A8"        # charcoal at 25% on sand: the site's border-shio-charcoal/25
SHADOW = "CFC9BF"      # indigo at 12% on sand: the site's hard 6px offset card shadow
MUTED = "5F625F"       # charcoal at ~75% on sand
HEAD, SERIF, BODY, MONO = "Bebas Neue", "Newsreader", "Plus Jakarta Sans", "JetBrains Mono"
W, H = 13.333, 7.5

COVER = dict(
    kicker="Seminar · Literature review",
    title=("Mechanistic Interpretability ", "for SIR"),
    question="Does a robot policy without object selection form an object set internally?",
    credits="Allen & Luca  ·  Group 4  ·  Supervisor: Paul Mattes  ·  Intuitive Robots Lab, KIT  ·  WS 2026/27",
)

PAPERS = [
    dict(n="P6", tag="Vision SAE · spatial · ResNet-18",
         title="Concept-SAE: Controllable & Invertible Concept Interface for SAEs",
         meta="Ding, Chen, Zhao, Xu · CUHK · 2025",
         did=["SAE on ResNet-18 feature maps", "Concept tokens: present? where?", "Free tokens: everything else"],
         result=["Concepts localized & disentangled", "Edits written back → controlled changes",
                 "Deep layers: spatially fused"],
         us=["Same backbone as SIR", "Concept masks ≈ our object boxes", "Tap layer4, fall back to layer3"],
         notes="Closest to our setup: same backbone, spatial grounding, edits written back into the network."),
    dict(n="P1", tag="Robot-policy SAE · OpenVLA, π0.5",
         title="Event-Grounded SAEs for VLA Policies",
         meta="Jin, Chatterjee, Kumar, Paleja · Purdue · 2026",
         did=["SAEs on OpenVLA & π0.5", "Features tied to gripper events", "Remove features in closed loop"],
         big="≈ 0%", big_caption="OpenVLA success, SAE spliced in",
         result=["π0.5 unaffected", "Event ranking → strongest effects"],
         us=["Check spliced success first", "Compare against random features"],
         notes="Good reconstruction does not mean a working policy: OpenVLA collapses, pi0.5 does not."),
    dict(n="P4", tag="SAE & causality · language models",
         title="Sparse Feature Circuits: Causal Graphs in LMs",
         meta="Marks, Rager, Michaud, Belinkov, Bau, Mueller · ICLR 2025",
         did=["SAE features + error term = exact model", "Rank features by attribution", "Confirm by ablation"],
         result=["Few features ≫ many neurons", "SHIFT: ablate spurious features → shortcut gone",
                 "Error term stays opaque"],
         us=["Keep the error term when splicing", "Rank before costly rollouts", "SHIFT ≈ removing an object"],
         notes="From which features exist to which features cause the behaviour."),
    dict(n="P7", tag="Vision SAE · CNN feature map",
         title="Aircraft Representations with SAEs",
         meta="Sharma · 2026",
         did=["SAE on ConvNeXt feature map", "Blur feature regions vs. random", "Suppress single features"],
         result=["Feature regions matter more than random", "Single feature: no flip",
                 "Coarse, partly polysemantic"],
         us=["Same tap point: before pooling", "Ablate feature sets per object", "Always random controls"],
         notes="Region ablations work, single features do not."),
    dict(n="P10", tag="Vision SAE · several models at once",
         title="Universal SAEs: Cross-Model Concept Alignment",
         meta="Thasarathan et al. · ICML 2025",
         did=["One SAE for several models", "Encode any model, decode all"],
         result=["Concepts: textures → object parts", "Universal concepts = most important",
                 "Only ViTs tested (DINOv2, SigLIP, ViT)"],
         us=["No ResNet evidence", "Per-cell camera features won't align", "Outlook only"],
         notes="Outlook: one concept space across models, not a direct fit for our per-cell SAE."),
]


def caps(s):
    """Uppercase for kickers, keeping Greek letters such as the pi in pi0.5 as they are."""
    return "".join(c if "Ͱ" <= c <= "Ͽ" else c.upper() for c in s)


def rgb(hex_):
    return RGBColor.from_string(hex_)


def plain(shape):
    """Remove the default shape style (theme fill, outline and shadow): every colour here is explicit."""
    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)
    return shape


def rect(slide, x, y, w, h, fill=None, line=None, line_w=0.75):
    s = plain(slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)))
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(line_w)
    else:
        s.line.fill.background()
    return s


def card(slide, x, y, w, h):
    """The website's editorial card: ivory, thin charcoal rule, hard indigo offset shadow."""
    rect(slide, x + 0.08, y + 0.08, w, h, fill=SHADOW)
    rect(slide, x, y, w, h, fill=IVORY, line=RULE)


def rule(slide, x1, y1, x2, y2, color=RULE, width=0.75):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)


def text(slide, x, y, w, h, paragraphs, size=14, color=CHARCOAL, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=0, tracking=None, line_spacing=None):
    """paragraphs: str, or a list of paragraphs; a paragraph is a str or a list of (text, overrides) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, para in enumerate([paragraphs] if isinstance(paragraphs, str) else paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(spacing)
        if line_spacing:
            p.line_spacing = line_spacing
        for txt, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = txt
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", False)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
            spc = o.get("tracking", tracking)
            if spc is not None:  # letter spacing in hundredths of a point, like the site's tracking-[0.14em]
                r._r.get_or_add_rPr().set("spc", str(spc))
    return tb


def dot_background(path):
    """The website's body texture: sand with two offset 24 px dot grids (scaled to 1920 x 1080)."""
    scale = 1920 / 1280
    img = Image.new("RGB", (1920, 1080), "#" + SAND)
    d = ImageDraw.Draw(img)
    step = 24 * scale
    for ox, color in ((0, (222, 214, 200)), (step / 2, (226, 219, 205))):
        y = ox
        while y < 1080:
            x = ox
            while x < 1920:
                d.ellipse([x, y, x + 1.6 * scale, y + 1.6 * scale], fill=color)
                x += step
            y += step
    img.save(path)


def new_slide(prs, background):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.shapes.add_picture(str(background), 0, 0, prs.slide_width, prs.slide_height)
    return s


def footer(slide, page, total):
    rule(slide, 0.6, 6.98, W - 0.6, 6.98)
    text(slide, 0.6, 7.07, 8, 0.25, "LITERATURE REVIEW · MECHANISTIC INTERPRETABILITY FOR SIR", size=8.5,
         color=MUTED, font=MONO, tracking=120)
    text(slide, W - 2.6, 7.07, 1.3, 0.25, f"{page:02d} / {total:02d}", size=8.5, color=MUTED, font=MONO,
         align=PP_ALIGN.RIGHT, tracking=120)
    slide.shapes.add_picture(str(LOGO), Inches(W - 1.12), Inches(7.04), height=Inches(0.26))


def cover_slide(prs, background):
    s = new_slide(prs, background)
    logo_h = 1.25
    logo_w = logo_h * 1055 / 512
    s.shapes.add_picture(str(LOGO), Inches((W - logo_w) / 2), Inches(0.85), height=Inches(logo_h))
    text(s, 1, 2.45, W - 2, 0.3, COVER["kicker"].upper(), size=11, color=VERMILLION, font=MONO,
         align=PP_ALIGN.CENTER, tracking=300)
    text(s, 0.4, 2.85, W - 0.8, 1.05, [[(COVER["title"][0], {}), (COVER["title"][1], {"color": VERMILLION})]],
         size=62, font=HEAD, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    rule(s, W / 2 - 0.6, 4.25, W / 2 + 0.6, 4.25, color=CHARCOAL, width=1)
    text(s, 1, 4.5, W - 2, 0.5, [[(COVER["question"], {"italic": True})]], size=22, font=SERIF,
         align=PP_ALIGN.CENTER)
    text(s, 1, 5.45, W - 2, 0.3, COVER["credits"], size=10.5, color=MUTED, font=MONO, align=PP_ALIGN.CENTER,
         tracking=40)
    s.notes_slide.notes_text_frame.text = ("Five papers, ordered from the one closest to our setup to the outlook: "
                                           "P6, P1, P4, P7, P10.")


def column(slide, x, y, w, h, label, items, dark=False, big=None, big_caption=None):
    """One card of the what-they-did -> result -> for-us row: a label and short keyword lines."""
    if dark:
        rect(slide, x + 0.08, y + 0.08, w, h, fill=SHADOW)
        rect(slide, x, y, w, h, fill=INDIGO)
        rect(slide, x, y, 0.09, h, fill=VERMILLION)
    else:
        card(slide, x, y, w, h)
    fg, label_color = (IVORY, SEAGLASS) if dark else (CHARCOAL, VERMILLION)
    text(slide, x + 0.35, y + 0.32, w - 0.6, 0.25, label, size=10, color=label_color, font=MONO, tracking=200)
    iy = y + 0.85
    if big:
        text(slide, x + 0.35, iy - 0.15, w - 0.6, 0.95, big, size=66, color=VERMILLION, font=HEAD,
             anchor=MSO_ANCHOR.MIDDLE)
        text(slide, x + 0.35, iy + 0.8, w - 0.6, 0.35, big_caption, size=12, color=MUTED, font=BODY)
        iy += 1.45
    text(slide, x + 0.35, iy, w - 0.6, y + h - iy - 0.2,
         [[("—  ", {"color": VERMILLION, "bold": True}), (t, {})] for t in items], size=17, color=fg, font=BODY,
         spacing=14, line_spacing=1.05)


def paper_slide(prs, background, p, page, total):
    s = new_slide(prs, background)
    text(s, 0.6, 0.5, 9, 0.25, caps(f"{p['n']} · {p['tag']}"), size=10, color=VERMILLION, font=MONO, tracking=200)
    text(s, 0.6, 0.82, 12.1, 0.6, p["title"].upper(), size=30, font=HEAD)
    text(s, 0.6, 1.42, 12, 0.35, [[(p["meta"], {"italic": True})]], size=14, color=MUTED, font=SERIF)
    rule(s, 0.6, 2.0, W - 0.6, 2.0)

    gap = 0.35
    cw = (W - 1.2 - 2 * gap - 0.08) / 3
    y, h = 2.45, 3.6
    column(s, 0.6, y, cw, h, "WHAT THEY DID", p["did"])
    column(s, 0.6 + cw + gap, y, cw, h, "RESULT", p["result"], big=p.get("big"), big_caption=p.get("big_caption"))
    column(s, 0.6 + 2 * (cw + gap), y, cw, h, "FOR US", p["us"], dark=True)
    for k in (1, 2):  # arrows between the cards: did -> result -> for us
        ax = 0.6 + k * (cw + gap) - gap / 2
        text(s, ax - 0.2, y + h / 2 - 0.25, 0.4, 0.5, "→", size=22, color=VERMILLION, font=BODY,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    footer(s, page, total)
    s.notes_slide.notes_text_frame.text = p["notes"]


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    cp = prs.core_properties
    cp.title = "Literature Review: Five Papers"
    cp.author = "Allen & Luca (Group 4)"
    cp.subject = "MIS seminar literature review"
    cp.comments = ("Cover and one slide per paper: Concept-SAE (P6), Event-grounded SAEs (P1), Sparse Feature "
                   "Circuits (P4), Aircraft SAE (P7) and Universal SAEs (P10), each in keywords: what they did, "
                   "the result and what it means for us.")
    with tempfile.TemporaryDirectory() as tmp:
        bg = Path(tmp) / "dots.png"
        dot_background(bg)
        cover_slide(prs, bg)
        for page, p in enumerate(PAPERS, start=2):
            paper_slide(prs, bg, p, page, len(PAPERS) + 1)
        prs.save(OUT)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
