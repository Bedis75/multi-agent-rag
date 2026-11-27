"""Light and dark themes: Streamlit's own colours for the widgets, plus a small CSS block for our elements."""

import streamlit as st
from streamlit import config as streamlit_config

PALETTES = {
    "light": {"base": "light", "primaryColor": "#1D4ED8", "backgroundColor": "#FFFFFF",
              "secondaryBackgroundColor": "#F3F4F6", "textColor": "#1F2328",
              "border": "#D0D7DE", "muted": "#59636E", "ok": "#1A7F37", "warn": "#9A6700",
              "node_llm": "#DBE5FB", "node_search": "#DDF4E4", "node_text": "#1F2328", "edge": "#8C959F"},
    "dark": {"base": "dark", "primaryColor": "#4C8DF6", "backgroundColor": "#0D1117",
             "secondaryBackgroundColor": "#161B22", "textColor": "#E6EDF3",
             "border": "#30363D", "muted": "#9198A1", "ok": "#3FB950", "warn": "#D29922",
             "node_llm": "#1C2D4F", "node_search": "#173A26", "node_text": "#E6EDF3", "edge": "#6E7681"},
}
STREAMLIT_THEME_KEYS = ["base", "primaryColor", "backgroundColor", "secondaryBackgroundColor", "textColor"]

CSS_TEMPLATE = """
<style>
/* Hide only the menu and deploy button: the toolbar itself holds the button that reopens the sidebar. */
#MainMenu, [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stDecoration"],
footer {{display: none;}}
[data-testid="stMainBlockContainer"] {{padding-top: 3.5rem; max-width: 1180px;}}
[data-testid="stHeader"] {{background: transparent;}}
.topbar-name {{font-size: 1.35rem; font-weight: 650; letter-spacing: -.01em;}}
.topbar-sub {{color: {muted}; font-size: .9rem;}}
.section-label {{color: {muted}; font-size: .75rem; font-weight: 600; text-transform: uppercase;
                 letter-spacing: .06em; margin: .2rem 0 .3rem 0;}}
.answer {{border: 1px solid {border}; border-left: 4px solid {ok}; border-radius: 8px; padding: 1rem 1.2rem;
          margin-bottom: .8rem;}}
.answer.not-found {{border-left-color: {warn};}}
.answer-status {{color: {muted}; font-size: .8rem; margin-bottom: .2rem;}}
.answer-short {{font-size: 1.4rem; font-weight: 650; margin-bottom: .4rem;}}
.answer-text {{line-height: 1.6;}}
.cite {{font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .78rem; padding: 0 .35rem;
        border: 1px solid {border}; border-radius: 4px; color: {primaryColor}; white-space: nowrap;}}
.stats {{display: flex; gap: 2.2rem; border-top: 1px solid {border}; border-bottom: 1px solid {border};
         padding: .55rem 0; margin-bottom: .6rem;}}
.stat-value {{font-weight: 650; font-size: 1.05rem;}}
.stat-label {{color: {muted}; font-size: .75rem;}}
.tag {{display: inline-block; font-size: .78rem; padding: .05rem .5rem; margin: 0 .35rem .35rem 0;
       border: 1px solid {border}; border-radius: 4px; color: {muted};}}
.column-title {{font-weight: 650; padding-bottom: .3rem; margin-bottom: .6rem; border-bottom: 1px solid {border};}}
</style>
"""


def current_mode() -> str:
    """The theme chosen by the user, kept in the page URL (?theme=dark) so a reload keeps it."""
    return "dark" if st.query_params.get("theme") == "dark" else "light"


def apply_theme(mode: str) -> None:
    """Set Streamlit's colours for this mode and rerun once if they changed (affects this local server)."""
    palette = PALETTES[mode]
    changed = False
    for key in STREAMLIT_THEME_KEYS:
        if streamlit_config.get_option(f"theme.{key}") != palette[key]:
            streamlit_config.set_option(f"theme.{key}", palette[key])
            changed = True
    if changed:
        st.rerun()
    st.markdown(CSS_TEMPLATE.format(**palette), unsafe_allow_html=True)


def switch_mode() -> None:
    """Toggle callback: write the new mode in the URL; the rerun applies it."""
    st.query_params["theme"] = "dark" if st.session_state["dark_mode"] else "light"
