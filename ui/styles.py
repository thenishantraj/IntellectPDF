"""
Adaptive Light & Dark Theme Styles for IntellectPDF.
Engineered for high contrast and readability across all widgets, cards, and chat bubbles.
"""


def get_app_css(theme: str = "Light") -> str:
    is_dark = theme == "Dark"
    bg = "#0B1120" if is_dark else "#F8FAFC"
    surface = "#111827" if is_dark else "#FFFFFF"
    surface_alt = "#1E293B" if is_dark else "#F1F5F9"
    text = "#F8FAFC" if is_dark else "#0F172A"
    muted = "#94A3B8" if is_dark else "#475569"
    border = "#1E293B" if is_dark else "#E2E8F0"
    badge_bg = "rgba(59, 130, 246, 0.18)" if is_dark else "#EFF6FF"
    badge_border = "rgba(96, 165, 250, 0.40)" if is_dark else "#BFDBFE"
    badge_text = "#93C5FD" if is_dark else "#1D4ED8"

    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, .stApp {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        background-color: {bg};
        color: {text};
    }}

    /* Hide sidebar cleanly */
    section[data-testid="stSidebar"],
    [data-testid="collapsedControl"] {{
        display: none !important;
    }}
    header[data-testid="stHeader"] {{
        background: transparent;
    }}

    .block-container {{
        max-width: 1220px;
        padding-top: 1.4rem;
        padding-bottom: 3rem;
    }}

    /* Topbar */
    .ip-topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 14px;
        border-bottom: 1px solid {border};
        margin-bottom: 18px;
    }}
    .ip-brand {{
        display: flex;
        align-items: center;
        gap: 12px;
    }}
    .ip-logo {{
        width: 44px;
        height: 44px;
        border-radius: 12px;
        background: linear-gradient(135deg, #2563EB, #4F46E5);
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.45rem;
    }}
    .ip-title {{
        font-size: 1.3rem;
        font-weight: 800;
        color: {text};
        line-height: 1.1;
    }}
    .ip-caption {{
        font-size: 0.8rem;
        color: {muted};
    }}

    /* Hero Section */
    .ip-hero {{
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.12) 0%, rgba(99, 102, 241, 0.12) 60%, rgba(16, 185, 129, 0.10) 100%);
        border: 1px solid {border};
        border-radius: 20px;
        padding: 36px 32px;
        text-align: center;
        margin-bottom: 22px;
    }}
    .ip-badge {{
        display: inline-block;
        padding: 5px 14px;
        border-radius: 999px;
        background: {badge_bg};
        border: 1px solid {badge_border};
        color: {badge_text};
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.4px;
        margin-bottom: 12px;
    }}
    .ip-hero h1 {{
        margin: 0 0 10px 0;
        font-size: 2.35rem;
        font-weight: 800;
        color: {text};
        line-height: 1.2;
    }}
    .ip-hero p {{
        margin: 0 auto;
        max-width: 740px;
        font-size: 1.02rem;
        color: {muted};
        line-height: 1.6;
    }}

    /* Feature & KPI Cards */
    .ip-card {{
        background: {surface};
        border: 1px solid {border};
        border-radius: 16px;
        padding: 20px 22px;
        margin-bottom: 14px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    }}
    .ip-card h4 {{
        margin: 0 0 6px 0;
        font-size: 1.05rem;
        font-weight: 700;
        color: {text};
    }}
    .ip-card p {{
        margin: 0;
        font-size: 0.9rem;
        color: {muted};
        line-height: 1.5;
    }}

    .ip-kpi {{
        background: {surface};
        border: 1px solid {border};
        border-radius: 14px;
        padding: 16px 18px;
    }}
    .ip-kpi-label {{
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: {muted};
    }}
    .ip-kpi-val {{
        font-size: 1.6rem;
        font-weight: 800;
        color: {text};
        margin-top: 4px;
    }}

    /* Inputs, Selectboxes, Chat Bubbles */
    [data-testid="stChatMessage"] {{
        background: {surface};
        border: 1px solid {border};
        border-radius: 14px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }}
    [data-testid="stFileUploader"] section {{
        background: {surface};
        border: 2px dashed {badge_border};
        border-radius: 16px;
    }}
    .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] {{
        background-color: {surface_alt} !important;
        color: {text} !important;
        border-color: {border} !important;
    }}

    /* Footer */
    .ip-footer {{
        margin-top: 34px;
        padding-top: 16px;
        border-top: 1px solid {border};
        text-align: center;
        font-size: 0.85rem;
        color: {muted};
    }}
    </style>
    """
