"""Hand-drawn comic-book UI styling for the PDF Question Answering Assistant."""

from __future__ import annotations

import streamlit as st

COMIC_CSS = """
<style>
/* 1. Google Fonts: Bangers for comic headings, Patrick Hand / Comic Neue for readable body text */
@import url('https://fonts.googleapis.com/css2?family=Bangers&family=Comic+Neue:wght@400;700&family=Patrick+Hand&display=swap');

:root {
    --comic-yellow: #FFE53B;
    --comic-blue: #5B86A6;
    --comic-purple: #6B3A78;
    --comic-ink: #1A1A1A;
    --comic-paper: #EDE4D3;
    --comic-paper-dark: #E0D3BB;
    --comic-paper-light: #FAF5E8;
}

/* 2. Global aged cream paper background with faint coffee-ring stains & subtle SVG grain */
[data-testid="stAppViewContainer"] {
    background-color: var(--comic-paper);
    background-image:
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='180' height='180'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='180' height='180' filter='url(%23n)' opacity='0.045'/%3E%3C/svg%3E"),
        radial-gradient(circle at 12% 14%, transparent 38px, rgba(168, 126, 78, 0.10) 40px, rgba(168, 126, 78, 0.13) 44px, transparent 47px),
        radial-gradient(circle at 89% 84%, transparent 52px, rgba(154, 112, 66, 0.09) 55px, rgba(154, 112, 66, 0.12) 60px, transparent 64px),
        radial-gradient(circle at 82% 18%, rgba(182, 146, 98, 0.06) 0%, transparent 90px);
    color: var(--comic-ink);
    font-family: 'Patrick Hand', 'Comic Neue', cursive, sans-serif;
    font-size: 18px;
}

/* Transparent top header bar so paper texture shows behind it */
[data-testid="stHeader"] {
    background: transparent;
}

/* 3. Body typography and accessibility contrast */
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] li,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] .stMarkdown {
    font-family: 'Patrick Hand', 'Comic Neue', cursive, sans-serif;
    font-size: 18px;
    line-height: 1.45;
    color: var(--comic-ink);
}

/* 4. Headings in Bangers comic display font (exclude .comic-title so its yellow fill stays intact) */
h1:not(.comic-title), h2, h3,
[data-testid="stHeading"] h1,
[data-testid="stHeading"] h2,
[data-testid="stHeading"] h3 {
    font-family: 'Bangers', cursive, sans-serif !important;
    letter-spacing: 1.2px !important;
    color: var(--comic-ink) !important;
}

/* 5. Main content panel: tan-to-dusty-mauve gradient, thick ink border, hard offset shadow */
[data-testid="stMainBlockContainer"] {
    background: linear-gradient(180deg, #D9C7A3 0%, #C4AC9E 52%, #A98BA6 100%);
    border: 4px solid var(--comic-ink);
    border-radius: 6px 10px 5px 9px;
    box-shadow: 6px 6px 0 var(--comic-ink);
    padding: 2rem 2rem 2.5rem 2rem;
    margin-top: 1rem;
    margin-bottom: 1.5rem;
    transform: rotate(-0.35deg);
}

/* Keep inner content crisp inside the slightly rotated main panel */
[data-testid="stMainBlockContainer"] > div {
    transform: rotate(0.35deg);
}

/* 6. Comic header banner with outlined Bangers title, SVG squiggle underline, and subtle doodles */
.comic-header {
    position: relative;
    padding: 0.4rem 0.5rem 0.9rem 0.5rem;
    margin-bottom: 0.75rem;
    overflow: hidden;
}

.comic-title {
    font-family: 'Bangers', cursive, sans-serif !important;
    font-size: clamp(2.1rem, 4.5vw, 3.2rem);
    letter-spacing: 2.5px;
    line-height: 1.12;
    color: var(--comic-yellow) !important;
    -webkit-text-stroke: 2.5px var(--comic-ink);
    paint-order: stroke fill;
    text-shadow: 4px 4px 0 var(--comic-ink);
    margin: 0;
}

.comic-squiggle {
    display: block;
    width: min(360px, 90%);
    height: 14px;
    margin-top: 4px;
}

.comic-subtitle {
    margin-top: 0.4rem;
    font-size: 18px;
    font-weight: 700;
    color: var(--comic-ink);
}

.comic-doodle {
    position: absolute;
    pointer-events: none;
    opacity: 0.22;
    user-select: none;
    font-size: 1.5rem;
}

.comic-doodle--tl { top: 2px; right: 42px; transform: rotate(-14deg); }
.comic-doodle--tr { top: 10px; right: 8px; transform: rotate(18deg); }
.comic-doodle--br { bottom: 6px; right: 20px; transform: rotate(-8deg); font-size: 1.2rem; }

/* 7. Sidebar: darker aged paper with thick right border and Bangers Settings heading */
[data-testid="stSidebar"] {
    background-color: var(--comic-paper-dark);
    border-right: 4px solid var(--comic-ink);
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] [data-testid="stHeading"] {
    font-family: 'Bangers', cursive, sans-serif !important;
    letter-spacing: 1px;
    color: var(--comic-ink);
}

/* 8. Comic buttons (primary yellow, secondary steel blue, destructive purple) with press effect */
[data-testid="stButton"] button,
[data-testid="stDownloadButton"] button {
    border: 3px solid var(--comic-ink) !important;
    border-radius: 5px 8px 4px 7px !important;
    box-shadow: 4px 4px 0 var(--comic-ink) !important;
    font-family: 'Bangers', cursive, sans-serif !important;
    font-size: 1.05rem !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
    transition: transform 0.08s ease, box-shadow 0.08s ease !important;
}

[data-testid="stBaseButton-primary"] {
    background-color: var(--comic-yellow) !important;
    color: var(--comic-ink) !important;
}

[data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button {
    background-color: var(--comic-blue) !important;
    color: var(--comic-ink) !important;
}

/* Clear chat / destructive button inside sidebar uses deep purple with crisp light text */
[data-testid="stSidebar"] [data-testid="stButton"] button {
    background-color: var(--comic-purple) !important;
    color: #FFFDF7 !important;
}

[data-testid="stSidebar"] [data-testid="stButton"] button p {
    color: #FFFDF7 !important;
    font-family: 'Bangers', cursive, sans-serif !important;
    letter-spacing: 1px !important;
}

[data-testid="stButton"] button:hover,
[data-testid="stButton"] button:active,
[data-testid="stDownloadButton"] button:hover,
[data-testid="stDownloadButton"] button:active {
    transform: translate(3px, 3px) !important;
    box-shadow: 1px 1px 0 var(--comic-ink) !important;
}

/* 9. Comic panel tabs: thick black border, yellow active tab */
[data-testid="stTabs"] [role="tablist"] {
    gap: 8px;
    border-bottom: 3px solid var(--comic-ink);
    padding-bottom: 6px;
}

[data-testid="stTabs"] [role="tab"] {
    background-color: var(--comic-paper-dark);
    border: 3px solid var(--comic-ink);
    border-radius: 6px 9px 3px 3px;
    box-shadow: 3px 3px 0 var(--comic-ink);
    padding: 0.35rem 0.9rem;
    font-family: 'Bangers', cursive, sans-serif;
    font-size: 1.05rem;
    letter-spacing: 1px;
    color: var(--comic-ink);
}

[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background-color: var(--comic-yellow);
    color: var(--comic-ink);
    transform: translateY(-2px);
}

/* 10. Chat messages styled as comic speech bubbles with CSS tails */
[data-testid="stChatMessage"] {
    position: relative;
    border: 3px solid var(--comic-ink);
    border-radius: 8px 12px 7px 10px;
    box-shadow: 4px 4px 0 var(--comic-ink);
    padding: 0.8rem 1rem;
    margin-bottom: 0.9rem;
    color: var(--comic-ink);
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background-color: #FFF6A9;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])::after {
    content: "";
    position: absolute;
    right: 18px;
    bottom: -12px;
    width: 16px;
    height: 12px;
    background-color: #FFF6A9;
    border-right: 3px solid var(--comic-ink);
    border-bottom: 3px solid var(--comic-ink);
    transform: skewX(-28deg);
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background-color: var(--comic-paper-light);
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])::after {
    content: "";
    position: absolute;
    left: 18px;
    bottom: -12px;
    width: 16px;
    height: 12px;
    background-color: var(--comic-paper-light);
    border-left: 3px solid var(--comic-ink);
    border-bottom: 3px solid var(--comic-ink);
    transform: skewX(28deg);
}

/* 11. Comic sticker badge for "From document" / "General knowledge (not from the PDF)" */
.comic-sticker {
    display: inline-block;
    padding: 2px 10px;
    margin-bottom: 6px;
    border: 2px solid var(--comic-ink);
    border-radius: 4px 7px 3px 6px;
    box-shadow: 2px 2px 0 var(--comic-ink);
    font-family: 'Bangers', cursive, sans-serif;
    font-size: 0.9rem;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    color: var(--comic-ink);
    transform: rotate(-1.4deg);
}

.comic-sticker--doc {
    background-color: var(--comic-yellow);
}

.comic-sticker--notfound {
    background-color: #D8D4CC;
}

.comic-sticker--general {
    background-color: #E2D1F0;
}

/* 12. Expanders (Sources & Abbreviations) as comic panels */
[data-testid="stExpander"] {
    background-color: var(--comic-paper-light);
    border: 3px solid var(--comic-ink) !important;
    border-radius: 6px 9px 5px 8px !important;
    box-shadow: 4px 4px 0 var(--comic-ink);
    margin-top: 0.45rem;
}

[data-testid="stExpander"] summary {
    font-family: 'Bangers', cursive, sans-serif;
    letter-spacing: 0.8px;
    color: var(--comic-ink);
}

/* 13. Inputs: chat input, selectbox, multiselect, file uploader, radio, and slider */
[data-testid="stChatInput"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-testid="stFileUploader"] section {
    background-color: var(--comic-paper-light) !important;
    border: 3px solid var(--comic-ink) !important;
    border-radius: 6px 9px 5px 8px !important;
    box-shadow: 3px 3px 0 var(--comic-ink) !important;
    color: var(--comic-ink) !important;
}

[data-testid="stRadio"] > div {
    background-color: var(--comic-paper-light);
    border: 2px solid var(--comic-ink);
    border-radius: 6px 8px 5px 7px;
    padding: 0.45rem 0.65rem;
    box-shadow: 3px 3px 0 var(--comic-ink);
}

/* Slider track (steel blue) and thumb (yellow with black border) */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background-color: var(--comic-yellow) !important;
    border: 2px solid var(--comic-ink) !important;
    box-shadow: 2px 2px 0 var(--comic-ink) !important;
}

[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:nth-child(2) {
    background-color: var(--comic-blue) !important;
}

/* 14. Alerts (info / warning / error) styled as comic callout boxes */
[data-testid="stAlert"] {
    border: 3px solid var(--comic-ink) !important;
    border-radius: 6px 9px 5px 8px !important;
    box-shadow: 4px 4px 0 var(--comic-ink) !important;
    color: var(--comic-ink) !important;
}

/* 15. Responsive adjustments for narrow windows / mobile viewports */
@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"] {
        transform: none;
        padding: 1rem 1rem 1.5rem 1rem;
        box-shadow: 4px 4px 0 var(--comic-ink);
    }
    [data-testid="stMainBlockContainer"] > div {
        transform: none;
    }
}
</style>
"""


def load_css() -> None:
    """Inject the hand-drawn comic-book CSS theme into the Streamlit app."""
    st.markdown(COMIC_CSS, unsafe_allow_html=True)
