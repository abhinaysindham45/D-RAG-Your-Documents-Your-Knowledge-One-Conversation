"""
design.py
=========
The visual identity of D-RAG, kept in one place:

  * colours and fonts (change them here and the whole app follows),
  * the global CSS used by the main page,
  * the robot avatar, drawn in code so no image has to be downloaded.

Edit the values in the COLOURS and FONTS sections to restyle the app.
"""

import base64
import functools
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw


# ============================================================
# COLOURS
# ============================================================
INK = "#0f1115"       # page background
PANEL = "#171b22"     # cards and the chat window
PANEL_2 = "#1f242d"   # inputs and message bubbles
LINE = "#2e3642"      # borders and dividers
CREAM = "#f4ead7"     # main text
MUTED = "#9aa4b2"     # secondary text
CORAL = "#ff7a59"     # accent: buttons, highlights, the robot


# ============================================================
# FONTS
# ============================================================
# Mansalva: a handwritten display face for the brand, headings and buttons.
# Shantell Sans: a hand-drawn face that stays readable in paragraphs and inputs.
# Mansalva is hard to read at paragraph length, so it is used only for short text.
DISPLAY_FONT = "'Mansalva', cursive"
BODY_FONT = "'Mansalva', 'cursive'"
#BODY_FONT = "'Shantell Sans', 'Segoe UI', sans-serif"

FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?"
    "family=Mansalva&family=Shantell+Sans:wght@400;600;700&display=swap');"
)

# Placeholders that css_tokens() replaces with the values above.
TOKENS = {
    "__INK__": INK,
    "__PANEL__": PANEL,
    "__PANEL_2__": PANEL_2,
    "__LINE__": LINE,
    "__CREAM__": CREAM,
    "__MUTED__": MUTED,
    "__CORAL__": CORAL,
    "__DISPLAY__": DISPLAY_FONT,
    "__BODY__": BODY_FONT,
}


def css_tokens(text, extra=None):
    """Replace the __TOKEN__ placeholders in a CSS string with real values."""
    mapping = dict(TOKENS)
    mapping.update(extra or {})
    for token, value in mapping.items():
        text = text.replace(token, value)
    return text


# ============================================================
# ROBOT AVATAR (drawn with Pillow, saved to the temp folder)
# ============================================================
ASSET_DIR = Path(tempfile.gettempdir()) / "d_rag_assets"
ROBOT_PNG = ASSET_DIR / "d_rag_robot_v2.png"


def _draw_robot_png(path, size=256):
    """
    Draw a friendly robot on a square ink tile. Coordinates are designed on a
    256-unit grid and scaled up 4x, then shrunk again, which smooths the edges.
    """
    scale = 4
    canvas_size = size * scale

    def p(value):
        """Convert a 256-grid coordinate into canvas pixels."""
        return int(value * canvas_size / 256)

    img = Image.new("RGBA", (canvas_size, canvas_size), INK)
    draw = ImageDraw.Draw(img)

    # Antenna and its ball
    draw.rectangle([p(124), p(40), p(132), p(72)], fill=CORAL)
    draw.ellipse([p(110), p(14), p(146), p(50)], fill=CORAL)

    # Ears
    draw.rectangle([p(16), p(108), p(38), p(160)], fill=CREAM)
    draw.rectangle([p(218), p(108), p(240), p(160)], fill=CREAM)

    # Head
    draw.rounded_rectangle([p(38), p(64), p(218), p(222)], radius=p(34), fill=CORAL)

    # Eyes: cream whites with ink pupils
    draw.ellipse([p(74), p(104), p(116), p(146)], fill=CREAM)
    draw.ellipse([p(140), p(104), p(182), p(146)], fill=CREAM)
    draw.ellipse([p(90), p(120), p(106), p(136)], fill=INK)
    draw.ellipse([p(156), p(120), p(172), p(136)], fill=INK)

    # Smile
    draw.rounded_rectangle([p(96), p(174), p(160), p(188)], radius=p(7), fill=INK)

    img.resize((size, size), Image.LANCZOS).save(path)


def robot_avatar_path():
    """Path to the robot PNG. It is created the first time it is needed."""
    if not ROBOT_PNG.exists():
        ASSET_DIR.mkdir(parents=True, exist_ok=True)
        _draw_robot_png(ROBOT_PNG)
    return str(ROBOT_PNG)


@functools.lru_cache(maxsize=1)
def robot_data_uri():
    """The robot as a data URI, so CSS can use it as a background image."""
    encoded = base64.b64encode(Path(robot_avatar_path()).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


# ============================================================
# GLOBAL CSS (main page)
# ============================================================
GLOBAL_CSS = """
__FONT_IMPORT__

/* ---------- Page ---------- */
.stApp { background: __INK__ !important; color: __CREAM__; }
html, body, .stApp, label, input, textarea,
[data-testid="stMarkdownContainer"] { font-family: __BODY__; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: __CREAM__;
    font-size: 1.05rem;
    line-height: 1.65;
}
[data-testid="stCaptionContainer"] p { color: __MUTED__ !important; font-size: 0.95rem; }
hr { border-color: __LINE__ !important; }
h1, h2, h3, h4 {
    font-family: __DISPLAY__ !important;
    color: __CREAM__ !important;
    font-weight: 400 !important;
}

/* ---------- Centered, half-width column ---------- */
.block-container {
    width: 50vw !important;
    max-width: 50vw !important;
    margin: 0 auto !important;
    padding: 40px 0 150px 0 !important;
}
@media (max-width: 900px) {
    .block-container { width: 92vw !important; max-width: 92vw !important; }
}

/* ---------- Brand ---------- */
div.brand-title {
    font-family: __DISPLAY__;
    font-size: 180px;
    line-height: 1;
    text-align: center;
    color: __CREAM__;
    margin: 0;
}
div.brand-title span { color: __CORAL__; }
div.brand-tagline {
    font-family: __DISPLAY__;
    font-size: 28px;
    text-align: center;
    color: __CORAL__;
    margin: 4px 0 18px 0;
}
p.brand-lede {
    text-align: center;
    color: __MUTED__;
    font-size: 1.1rem;
    line-height: 1.6;
    max-width: 620px;
    margin: 0 auto 34px auto;
}
@media (max-width: 900px) {
    div.brand-title { font-size: 96px; }
}

/* ---------- Source choice: Upload PDF / Paste URL ---------- */
div[role="radiogroup"] { justify-content: center; gap: 32px; }
div[role="radiogroup"] p { font-size: 1.1rem; color: __CREAM__; }

/* ---------- Field labels ---------- */
[data-testid="stFileUploader"] label p,
[data-testid="stWidgetLabel"] p {
    font-family: __DISPLAY__ !important;
    font-size: 1.5rem !important;
    color: __CREAM__ !important;
}

/* ---------- Upload area: taller, sharp corners ---------- */
[data-testid="stFileUploaderDropzone"] {
    min-height: 100px !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 14px !important;
    padding: 40px 32px !important;
    background: __PANEL__ !important;
    border: 1.5px dashed __LINE__ !important;
    border-radius: 10px !important;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: __CORAL__ !important; }
[data-testid="stFileUploaderDropzone"] button {
    border-radius: 0 !important;
    background: __PANEL_2__ !important;
    color: __CREAM__ !important;
    border: 1px solid __LINE__ !important;
    font-family: __DISPLAY__ !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderDropzoneInstructions"] span { color: __MUTED__ !important; }
[data-testid="stFileUploaderFile"] {
    background: __PANEL_2__ !important;
    border-radius: 0 !important;
}

/* ---------- Text input (URL) ---------- */
[data-testid="stTextInput"] input {
    background: __PANEL_2__ !important;
    color: __CREAM__ !important;
    border: 1px solid __LINE__ !important;
    border-radius: 0 !important;
    font-family: __BODY__ !important;
    font-size: 1rem;
    padding: 0.7rem 0.9rem;
}
[data-testid="stTextInput"] input:focus {
    border-color: __CORAL__ !important;
    box-shadow: none !important;
}
[data-baseweb="input"], [data-baseweb="base-input"] { border-radius: 0 !important; }

/* ---------- Buttons ---------- */
div.st-key-analyze_wrap button {
    width: auto !important;
    padding: 0.3rem 1.4rem !important;
    background: __CORAL__ !important;
    color: __INK__ !important;
    border: none !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    font-family: __DISPLAY__ !important;
}
div.st-key-analyze_wrap button p {
    color: __INK__ !important;
    font-family: __DISPLAY__ !important;
    font-size: 1.15rem !important;
}
div.st-key-analyze_wrap button:hover { background: #ff9676 !important; }

/* ---------- Section headings and notes ---------- */
div.section-title {
    font-family: __DISPLAY__;
    font-size: 48px;
    line-height: 1.1;
    color: __CREAM__;
    margin: 0;
}
div.section-meta {
    color: __MUTED__;
    font-size: 0.95rem;
    margin: 4px 0 18px 0;
}
p.caption-line {
    color: __MUTED__;
    font-size: 0.95rem;
    margin: 0;
    font-family: __DISPLAY__;  
}

/* ---------- Containers and alerts: sharp corners ---------- */
[data-testid="stExpander"] {
    border-radius: 0 !important;
    border: 1px solid __LINE__ !important;
    background: __PANEL__ !important;
}
[data-testid="stAlert"] { border-radius: 0 !important; }
[data-testid="stAlert"] p { font-family: __BODY__ !important; }
[data-testid="stStatusWidget"] { border-radius: 0 !important; }
"""


def global_css():
    """The complete <style> block for the main page."""
    return "<style>" + css_tokens(GLOBAL_CSS, {"__FONT_IMPORT__": FONT_IMPORT}) + "</style>"