"""
Look and feel of the "সুরক্ষা" app: colours, fonts, illustrations and small
HTML helpers. app.py contains the logic; this file only contains design.

Nothing here touches the data or the models.
"""
import math

# ------------------------------------------------------------------
# Colours (one place, so the whole app stays consistent)
# ------------------------------------------------------------------
GREEN_DARK = "#14532D"
GREEN = "#1F7A45"
GREEN_SOFT = "#7CC79A"
MINT = "#E3F2E8"
PAGE_BG = "#F2F7F3"
INK = "#16301F"
MUTED = "#5B7365"
RAIN_BLUE = "#2A86C9"
RISK_RED = "#D64545"
AMBER = "#E8A33A"
AMBER_DARK = "#C98A1A"   # darker amber, readable as a thin chart line
FONT = "'Hind Siliguri', 'Noto Sans Bengali', 'Nirmala UI', sans-serif"

# ------------------------------------------------------------------
# Bangla numbers and months
# ------------------------------------------------------------------
_BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
BN_MONTHS = ["জানু", "ফেব্রু", "মার্চ", "এপ্রি", "মে", "জুন",
             "জুলা", "আগ", "সেপ্টে", "অক্টো", "নভে", "ডিসে"]
BN_MONTHS_FULL = ["জানুয়ারি", "ফেব্রুয়ারি", "মার্চ", "এপ্রিল", "মে", "জুন",
                  "জুলাই", "আগস্ট", "সেপ্টেম্বর", "অক্টোবর", "নভেম্বর", "ডিসেম্বর"]


def bn(value, fmt="{}"):
    """Format a number, then write its digits in Bangla. bn(32.5, '{:.1f}') -> '৩২.৫'"""
    return fmt.format(value).translate(_BN_DIGITS)


def bn_date(ts):
    """2025-10-26 -> '২৬ অক্টোবর ২০২৫'"""
    return f"{bn(ts.day)} {BN_MONTHS_FULL[ts.month - 1]} {bn(ts.year)}"


def bn_short_date(ts):
    """2025-10-26 -> '২৬ অক্টো'"""
    return f"{bn(ts.day)} {BN_MONTHS[ts.month - 1]}"


# ------------------------------------------------------------------
# Small SVG pieces
# ------------------------------------------------------------------
def mosquito_shapes(color="#1E2A22"):
    """The mosquito drawing itself, on a 64x64 grid (original artwork)."""
    return f"""
  <g stroke="{color}" stroke-width="2.2" stroke-linecap="round" fill="none">
    <path d="M30 30 L14 22"/><path d="M30 34 L12 38"/><path d="M31 37 L18 52"/>
    <path d="M34 30 L50 22"/><path d="M34 34 L52 38"/><path d="M33 37 L46 52"/>
    <path d="M32 18 L32 8"/>
  </g>
  <ellipse cx="24" cy="24" rx="10" ry="4.5" fill="#BFD7E8" opacity=".85" transform="rotate(-30 24 24)"/>
  <ellipse cx="40" cy="24" rx="10" ry="4.5" fill="#BFD7E8" opacity=".85" transform="rotate(30 40 24)"/>
  <circle cx="32" cy="20" r="4" fill="{color}"/>
  <ellipse cx="32" cy="34" rx="4.5" ry="12" fill="{color}"/>
  <path d="M28.5 30h7M28 35h8M28.5 40h7" stroke="#F2F2F2" stroke-width="1.4"/>"""


def mosquito_svg(size=34):
    return f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" aria-hidden="true">{mosquito_shapes()}</svg>'


def shield_logo_svg(size=58):
    """App logo: green shield, red ring, crossed-out mosquito."""
    return f"""
<svg width="{size}" height="{size}" viewBox="0 0 64 64" aria-hidden="true">
  <path d="M32 3 L57 12 V30 C57 46 46 56 32 61 C18 56 7 46 7 30 V12 Z" fill="{GREEN}"/>
  <path d="M32 8 L52 15 V30 C52 43 43 51 32 56 C21 51 12 43 12 30 V15 Z" fill="#fff"/>
  <circle cx="32" cy="31" r="15" fill="none" stroke="{RISK_RED}" stroke-width="3.2"/>
  <g transform="translate(18.5 17.5) scale(0.42)">{mosquito_shapes()}</g>
  <path d="M21.5 20.5 L42.5 41.5" stroke="{RISK_RED}" stroke-width="3.2" stroke-linecap="round"/>
</svg>"""


def hero_illustration_svg():
    """Hills, port cranes, a ship and a big protective shield (original artwork)."""
    return f"""
<svg class="hero-art" viewBox="0 0 520 260" preserveAspectRatio="xMaxYMax meet" aria-hidden="true">
  <defs>
    <linearGradient id="shieldG" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#2E9A5B"/><stop offset="1" stop-color="{GREEN_DARK}"/>
    </linearGradient>
    <linearGradient id="seaG" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#8FCBE8"/><stop offset="1" stop-color="#4FA3D1"/>
    </linearGradient>
  </defs>
  <!-- far hills -->
  <path d="M120 200 C170 120 220 140 260 110 C300 80 350 120 390 95 C430 72 480 110 520 100 V260 H120 Z" fill="#A9D8B4"/>
  <!-- near hills -->
  <path d="M200 225 C250 170 300 190 340 160 C380 135 430 175 470 150 C495 138 510 145 520 150 V260 H200 Z" fill="#5FB57C"/>
  <path d="M300 240 C340 205 380 215 420 195 C460 178 500 200 520 196 V260 H300 Z" fill="#3E9A60"/>
  <!-- sea -->
  <rect x="-900" y="222" width="1200" height="38" fill="url(#seaG)"/>
  <!-- port cranes -->
  <g stroke="#D9534F" stroke-width="4" fill="none" stroke-linejoin="round">
    <path d="M40 222 V150 M62 222 V150 M36 150 H110 M62 150 L40 172 M62 170 L40 192"/>
    <path d="M100 150 V185" stroke-width="2"/>
    <path d="M118 222 V160 M138 222 V160 M112 160 H176 M138 160 L118 180"/>
    <path d="M166 160 V190" stroke-width="2"/>
  </g>
  <!-- ship -->
  <path d="M150 230 H262 L250 246 H160 Z" fill="#2B4A6F"/>
  <rect x="170" y="216" width="18" height="14" fill="#E07B39"/>
  <rect x="190" y="212" width="18" height="18" fill="#3D86C6"/>
  <rect x="210" y="218" width="18" height="12" fill="#F2C14E"/>
  <rect x="234" y="206" width="16" height="24" fill="#F4F4F4"/>
  <!-- shield -->
  <g transform="translate(330 30)">
    <path d="M70 0 L134 22 V78 C134 124 106 154 70 168 C34 154 6 124 6 78 V22 Z" fill="url(#shieldG)"/>
    <path d="M70 12 L122 30 V78 C122 115 100 140 70 152 C40 140 18 115 18 78 V30 Z" fill="#FFFFFF"/>
    <circle cx="70" cy="82" r="38" fill="none" stroke="{RISK_RED}" stroke-width="7"/>
    <g transform="translate(40 52) scale(0.95)">{mosquito_shapes()}</g>
    <path d="M44 56 L96 108" stroke="{RISK_RED}" stroke-width="7" stroke-linecap="round"/>
  </g>
</svg>"""


def skyline_svg():
    """Small decorative city line for the bottom of the sidebar."""
    return f"""
<svg viewBox="0 0 240 70" width="100%" aria-hidden="true">
  <path d="M0 60 C40 40 70 52 110 44 C150 36 190 50 240 42 V70 H0 Z" fill="{MINT}"/>
  <g fill="{GREEN_SOFT}" opacity=".8">
    <rect x="30" y="34" width="12" height="26"/><rect x="46" y="26" width="10" height="34"/>
    <rect x="150" y="30" width="14" height="30"/><rect x="168" y="22" width="10" height="38"/>
    <rect x="182" y="36" width="12" height="24"/>
  </g>
  <path d="M70 50 Q105 20 140 50" stroke="{GREEN_SOFT}" stroke-width="3" fill="none"/>
  <path d="M80 50 V40 M95 50 V32 M115 50 V32 M130 50 V40" stroke="{GREEN_SOFT}" stroke-width="2"/>
</svg>"""


def gauge_svg(probability, threshold=0.5):
    """
    Half-circle gauge. The arc goes green -> amber -> red; a dark marker shows
    the model's probability that next week is a HIGH-RISK week.
    """
    p = max(0.0, min(1.0, float(probability)))
    cx, cy, r = 120, 118, 92
    angle = math.pi * (1 - p)                      # 180 deg (left) .. 0 deg (right)
    mx, my = cx + r * math.cos(angle), cy - r * math.sin(angle)
    tx = cx + r * math.cos(math.pi * (1 - threshold))
    ty = cy - r * math.sin(math.pi * (1 - threshold))
    return f"""
<svg viewBox="0 0 240 140" width="100%" style="max-width:280px" role="img"
     aria-label="High-risk probability {p:.0%}">
  <defs>
    <linearGradient id="gaugeG" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#3FAE5E"/><stop offset=".5" stop-color="{AMBER}"/>
      <stop offset="1" stop-color="{RISK_RED}"/>
    </linearGradient>
  </defs>
  <path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" fill="none"
        stroke="url(#gaugeG)" stroke-width="20" stroke-linecap="round"/>
  <circle cx="{tx:.1f}" cy="{ty:.1f}" r="3" fill="#fff"/>
  <circle cx="{mx:.1f}" cy="{my:.1f}" r="11" fill="#fff" stroke="{INK}" stroke-width="4"/>
  <g transform="translate({cx - 19} {cy - 66}) scale(0.6)">{mosquito_shapes()}</g>
</svg>"""


# ------------------------------------------------------------------
# Global CSS
# ------------------------------------------------------------------
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@400;500;600;700&display=swap');

html, body, [class*="st-"], .stMarkdown, button, input, textarea, select {{
  font-family: {FONT};
}}
.stApp {{ background: {PAGE_BG}; color: {INK}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"] {{ display: none; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }}
h1, h2, h3 {{ color: {INK}; font-family: {FONT}; letter-spacing: 0; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid #E3ECE6; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
.brand {{ display: flex; gap: .7rem; align-items: center; padding: .2rem 0 1.1rem;
          border-bottom: 1px solid #E8F0EA; margin-bottom: 1rem; }}
.brand-name {{ font-size: 2.1rem; font-weight: 700; color: {GREEN_DARK}; line-height: 1.05; }}
.brand-tag {{ font-size: .78rem; color: {MUTED}; line-height: 1.3; }}

section[data-testid="stSidebar"] [role="radiogroup"] {{ gap: .25rem; width: 100%; align-items: stretch; }}
section[data-testid="stSidebar"] .stRadio, section[data-testid="stSidebar"] .stRadio > div {{ width: 100%; }}
/* each menu item (works with both older and newer Streamlit radio markup) */
section[data-testid="stSidebar"] [role="radiogroup"] label {{
  display: flex; padding: .7rem .95rem; border-radius: 14px; width: 100%; margin: 0;
  transition: background .15s ease; cursor: pointer;
}}
section[data-testid="stSidebar"] [role="radiogroup"] label > div > div:first-child:not([data-testid]),
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child:not([data-testid]):has(> div:empty) {{ display: none; }}
section[data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size: 1.05rem; font-weight: 500; color: {INK}; }}
section[data-testid="stSidebar"] [role="radiogroup"] label p span[role="img"] {{ margin-right: .45rem; color: {GREEN}; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: #F1F7F3; }}
section[data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"],
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: {MINT}; }}
section[data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"] p,
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color: {GREEN_DARK}; font-weight: 700; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:focus-within {{ outline: 2px solid {GREEN}; outline-offset: 1px; }}
.side-foot {{ margin-top: 2.5rem; }}
.side-foot p {{ font-size: .95rem; font-weight: 600; color: {INK}; margin: .3rem 0 0; line-height: 1.45; }}

/* ---------- cards ---------- */
.card {{ background: #FFFFFF; border-radius: 22px; padding: 1.25rem 1.4rem;
         border: 1px solid #E3ECE6; margin-bottom: 1rem; }}
.card h3 {{ font-size: 1.25rem; font-weight: 700; margin: 0 0 .7rem; padding: 0;
            display: flex; gap: .5rem; align-items: center; }}
.card .sub {{ color: {MUTED}; font-size: .9rem; margin: 0; }}
div[class*="st-key-card"] {{ background: #FFFFFF; border-radius: 22px; padding: 1.1rem 1.3rem .6rem;
                             border: 1px solid #E3ECE6; }}

/* ---------- hero ---------- */
.hero {{ position: relative; overflow: hidden; border-radius: 26px; min-height: 270px;
         background: linear-gradient(180deg, #DDEFF8 0%, #EAF6EE 100%);
         padding: 2rem 2.2rem; margin-bottom: 1rem; }}
.hero h1 {{ font-size: clamp(2rem, 3.4vw, 3rem); font-weight: 700; color: {GREEN_DARK};
            margin: 0 0 .6rem; padding: 0; line-height: 1.15; }}
.hero p {{ font-size: 1.15rem; color: #2E4A39; max-width: 25ch; line-height: 1.6; margin: 0 0 1.2rem; }}
.hero .hero-art {{ position: absolute; right: 0; bottom: 0; height: 100%; width: 62%; overflow: visible; }}
.hero-copy {{ position: relative; z-index: 2; }}
.place-chip {{ position: absolute; top: 1.1rem; right: 1.2rem; z-index: 3; background: #fff;
               border-radius: 999px; padding: .4rem .9rem; font-weight: 600; font-size: .95rem;
               display: flex; align-items: center; gap: .35rem; }}
a.cta {{ display: inline-block; background: {GREEN_DARK}; color: #fff !important; text-decoration: none;
         padding: .75rem 1.5rem; border-radius: 999px; font-weight: 600; font-size: 1.05rem; }}
a.cta:hover {{ background: {GREEN}; }}
a.cta:focus-visible {{ outline: 3px solid {AMBER}; outline-offset: 2px; }}

/* ---------- quick tiles ---------- */
.tiles {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .8rem; margin-bottom: 1rem; }}
a.tile {{ display: flex; gap: .7rem; align-items: center; background: #fff; border: 1px solid #E3ECE6;
          border-radius: 18px; padding: .85rem 1rem; text-decoration: none; color: {INK} !important; }}
a.tile:hover {{ border-color: {GREEN_SOFT}; }}
a.tile:focus-visible {{ outline: 2px solid {GREEN}; }}
.tile .ico {{ width: 46px; height: 46px; border-radius: 14px; display: grid; place-items: center;
              font-size: 1.45rem; flex: none; }}
.tile b {{ display: block; font-size: 1rem; }}
.tile span {{ font-size: .8rem; color: {MUTED}; }}

/* ---------- weather input cards ---------- */
.wx {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .8rem; }}
.wx div {{ background: #F5FAF6; border-radius: 16px; padding: .8rem 1rem; display: flex; gap: .6rem; align-items: center; }}
.wx .e {{ font-size: 1.8rem; }}
.wx b {{ display: block; font-size: .95rem; font-weight: 600; }}
.wx span {{ font-size: 1.3rem; font-weight: 700; color: {GREEN_DARK}; }}

/* ---------- risk + metrics ---------- */
.risk-label {{ font-size: 1.9rem; font-weight: 700; text-align: center; margin: -.3rem 0 .1rem; }}
.risk-prob {{ text-align: center; color: {MUTED}; font-size: .95rem; }}
.metric-row {{ display: flex; justify-content: space-between; align-items: center;
               padding: .5rem .2rem; border-bottom: 1px solid #EEF3EF; font-size: 1rem; }}
.metric-row:last-of-type {{ border-bottom: none; }}
.pill {{ background: {MINT}; color: {GREEN_DARK}; font-weight: 700; border-radius: 999px;
         padding: .2rem .8rem; min-width: 3.6rem; text-align: center; }}
.pill.warn {{ background: #FCEBD5; color: #8A5300; }}
.status {{ background: {MINT}; color: {GREEN_DARK}; border-radius: 14px; padding: .65rem .9rem;
           font-weight: 700; font-size: 1.05rem; margin-bottom: .6rem; }}
.note {{ font-size: .85rem; color: {MUTED}; line-height: 1.55; margin: .5rem 0 0; }}
.big-num {{ font-size: 2.4rem; font-weight: 700; color: {GREEN_DARK}; line-height: 1.1; }}

/* Streamlit widgets inside our pages */
.stButton button, .stDownloadButton button {{ border-radius: 999px; }}
[data-testid="stMetricValue"] {{ color: {GREEN_DARK}; }}

@media (max-width: 1100px) {{
  .tiles, .wx {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .hero .hero-art {{ opacity: .35; width: 100%; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; }} }}
</style>
"""


def card(title, body, icon=""):
    """Return one white card as HTML."""
    return f'<div class="card"><h3>{icon}{title}</h3>{body}</div>'
