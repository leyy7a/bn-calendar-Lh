"""ui_style.py - Notion-inspired look for the Streamlit app (CSS + small HTML helpers)."""

import html

import altair as alt
import streamlit as st

TEXT, MUTED, LINE = "#37352F", "#787774", "#E9E9E7"
ACCENT, NEUTRAL = "#2383E2", "#D3D1CB"

# Notion's tag colours (background, text)
TAG = {
    "gray": ("#E3E2E0", "#32302C"), "brown": ("#EEE0DA", "#442A1E"),
    "orange": ("#FADEC9", "#49290E"), "yellow": ("#FDECC8", "#402C1B"),
    "green": ("#DBEDDB", "#1C3829"), "blue": ("#D3E5EF", "#183347"),
    "purple": ("#E8DEEE", "#412454"), "pink": ("#F5E0E9", "#4C2337"),
    "red": ("#FFE2DD", "#5D1715"),
}
# Callout backgrounds
CALLOUT = {"gray": "#F1F1EF", "blue": "#E7F3F8", "yellow": "#FBF3DB", "green": "#EDF3EC",
           "red": "#FDEBEC", "purple": "#F6F3F9", "orange": "#FAEBDD"}

# Typography: Inter (named NotionInter first in the stack) for headings, interface
# text and most body copy; Lyon Text for longer reading text (callouts, explanations).
# Inter is open source and loaded from Google Fonts.  Lyon Text is a commercial
# font: put your licensed .woff2 files in static/fonts/ (see the README there);
# without them the free Source Serif 4 is used instead.
SANS = ('"NotionInter", "Inter", ui-sans-serif, -apple-system, BlinkMacSystemFont, '
        '"Segoe UI", Helvetica, Arial, sans-serif, "Apple Color Emoji", "Segoe UI Emoji"')
SERIF = ('"Lyon Text", "Source Serif 4", Georgia, "Times New Roman", serif, '
         '"Apple Color Emoji", "Segoe UI Emoji"')

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
@font-face {{ font-family: "Lyon Text"; font-weight: 400; font-style: normal; font-display: swap;
  src: url("app/static/fonts/LyonText-Regular.woff2") format("woff2"),
       local("Lyon Text"), local("LyonText-Regular"); }}
@font-face {{ font-family: "Lyon Text"; font-weight: 400; font-style: italic; font-display: swap;
  src: url("app/static/fonts/LyonText-RegularItalic.woff2") format("woff2"),
       local("Lyon Text Italic"), local("LyonText-RegularItalic"); }}
@font-face {{ font-family: "Lyon Text"; font-weight: 600; font-style: normal; font-display: swap;
  src: url("app/static/fonts/LyonText-Semibold.woff2") format("woff2"),
       local("Lyon Text Semibold"), local("LyonText-Semibold"); }}

html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select, label,
[data-testid="stWidgetLabel"], [data-baseweb="tab"], [data-testid="stCaptionContainer"] {{
  font-family: {SANS} !important;
  color: {TEXT};
}}
h1, h2, h3, h4, .np-title, .np-decision,
[data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li, [data-testid="stCaptionContainer"] p,
[data-baseweb="select"] div, [data-baseweb="input"] input, [data-baseweb="radio"] div,
[data-testid="stExpander"] summary p, [data-testid="stTab"] p {{ font-family: {SANS} !important; }}
/* reading text in the serif */
.np-callout, .np-callout div, .np-callout b, .np-serif, [data-testid="stMarkdownContainer"] .np-serif p,
.np-serif li, .np-serif b {{ font-family: {SERIF} !important;
  font-size: 16px; }}
[data-testid="stAppViewContainer"] .main .block-container,
[data-testid="stMainBlockContainer"] {{
  max-width: 1180px; padding-top: 0 !important; padding-left: 3.5rem; padding-right: 3.5rem;
}}
[data-testid="stHeader"] {{ background: transparent; }}
h1, h2, h3, h4 {{ color: {TEXT} !important; font-weight: 600 !important; letter-spacing: -0.01em; }}
h2 {{ font-size: 1.5rem !important; margin-top: 1.6rem !important; }}
h3 {{ font-size: 1.25rem !important; }}
h4 {{ font-size: 1.05rem !important; }}
p, li, label, .stCaption {{ line-height: 1.55; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: {MUTED} !important; }}
hr {{ border-color: {LINE} !important; margin: 1.2rem 0 !important; }}

/* page cover, icon, title, properties */
.np-cover {{ height: 150px; margin: 0 -3.5rem; border-radius: 0;
  background: linear-gradient(120deg, #E7F3F8 0%, #F6F3F9 45%, #FBF3DB 100%); }}
.np-icon {{ font-size: 72px; line-height: 1; margin-top: -42px; }}
.np-title {{ font-size: 40px; font-weight: 700; color: {TEXT}; margin: 10px 0 6px 0;
  letter-spacing: -0.02em; }}
.np-props {{ margin: 6px 0 10px 0; }}
.np-prop {{ display: flex; align-items: center; min-height: 34px; font-size: 14px; }}
.np-prop-name {{ width: 160px; color: {MUTED}; flex-shrink: 0; }}
.np-prop-val {{ color: {TEXT}; }}

/* tags */
.np-tag {{ display: inline-block; padding: 0 7px; margin: 0 6px 3px 0; border-radius: 3px;
  font-size: 13px; line-height: 21px; white-space: nowrap; }}

/* callouts */
.np-callout {{ display: flex; gap: 10px; padding: 14px 16px 14px 12px; border-radius: 4px;
  margin: 6px 0 12px 0; font-size: 15px; line-height: 1.5; color: {TEXT}; }}
.np-callout .ic {{ font-size: 20px; line-height: 1.2; }}

/* big decision line */
.np-decision {{ font-size: 22px; font-weight: 600; margin: 8px 0 2px 0; color: {TEXT}; }}
.np-sub {{ color: {MUTED}; font-size: 14px; margin-bottom: 8px; }}

/* tabs: quiet, underlined like Notion view tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ height: 38px; padding: 0 10px; border-radius: 4px 4px 0 0;
  color: {MUTED}; font-weight: 500; }}
.stTabs [data-baseweb="tab"]:hover {{ background: rgba(55,53,47,0.06); }}
.stTabs [aria-selected="true"] {{ color: {TEXT} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {TEXT} !important; height: 2px; }}

/* buttons: subtle grey hover, one blue primary */
.stButton > button, .stDownloadButton > button {{
  border: 1px solid rgba(55,53,47,0.16) !important; border-radius: 4px !important;
  background: #FFFFFF !important; color: {TEXT} !important; font-weight: 500;
  box-shadow: none !important; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ background: rgba(55,53,47,0.06) !important; }}
.stButton > button[kind="primary"] {{ background: {ACCENT} !important; color: #fff !important;
  border-color: {ACCENT} !important; }}
.stButton > button[kind="primary"]:hover {{ background: #0B6EC5 !important; }}

/* inputs */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"],
.stDateInput > div > div, .stTimeInput > div > div, .stNumberInput > div > div {{
  border-radius: 4px !important; border-color: rgba(55,53,47,0.16) !important;
  background: #FFFFFF !important; }}

/* expanders look like Notion toggles */
[data-testid="stExpander"] details {{ border: none !important; border-radius: 4px; }}
[data-testid="stExpander"] summary {{ padding-left: 2px; font-weight: 500; }}
[data-testid="stExpander"] summary:hover {{ background: rgba(55,53,47,0.04); }}

/* tables */
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 4px; }}
[data-testid="stFileUploaderDropzone"] {{ background: #FFFFFF; border: 1px dashed rgba(55,53,47,0.2);
  border-radius: 4px; padding: 6px; }}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def tag(text, color="gray"):
    bg, fg = TAG[color]
    return f'<span class="np-tag" style="background:{bg};color:{fg}">{html.escape(str(text))}</span>'


def serif(text_html):
    """Longer reading text in the serif (Lyon Text)."""
    st.markdown(f'<div class="np-serif">{text_html}</div>', unsafe_allow_html=True)


def callout(text_html, icon="💡", color="gray"):
    st.markdown(f'<div class="np-callout" style="background:{CALLOUT[color]}">'
                f'<div class="ic">{icon}</div><div>{text_html}</div></div>',
                unsafe_allow_html=True)


def page_header(icon, title, props):
    """props: list of (icon+name, value_html)"""
    rows = "".join(f'<div class="np-prop"><div class="np-prop-name">{html.escape(n)}</div>'
                   f'<div class="np-prop-val">{v}</div></div>' for n, v in props)
    st.markdown(f'<div class="np-cover"></div><div class="np-icon">{icon}</div>'
                f'<div class="np-title">{html.escape(title)}</div>'
                f'<div class="np-props">{rows}</div>', unsafe_allow_html=True)


def chart_style(chart):
    return (chart.configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#EDECE9",
                            domainColor=LINE, tickColor=LINE, labelFontSize=12, titleFontSize=12,
                            titleFontWeight=400)
            .configure_text(color=TEXT, fontSize=12)
            .configure(font="NotionInter, Inter, ui-sans-serif, -apple-system, Segoe UI, Helvetica, Arial"))
