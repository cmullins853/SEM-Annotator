from nicegui import ui

# ── Color constants (importable by other modules) ──────────────────────────────
# Change values here to retheme the entire app.
#
# One neutral graphite ramp for every surface, border and text role, so the chrome
# never tints how a greyscale SEM micrograph reads. One accent, used rarely: the
# primary action, the selection and the calibrated value.

# Accent
PRIMARY        = '#60a5fa'   # the one accent — primary action, selection, key figure
ON_PRIMARY     = '#0b1424'   # text on the accent (white on #60a5fa fails 4.5:1)

# Surfaces  (graphite, dark)
SIDEBAR_BG     = '#0f0f10'   # deepest surface — sidebar, log
PAGE_BG        = '#141415'   # page / center content
CARD_BG        = '#19191b'   # cards, header, dialogs
RAISED_BG      = '#232325'   # inputs, active toggle, secondary buttons, tip banner

# Text roles
TEXT_PRIMARY   = '#ededed'
TEXT_SECONDARY = '#a1a1a6'
TEXT_MUTED     = '#85858b'   # meta, captions, icons

# Hairlines (primary text at low opacity)
HAIRLINE       = 'rgba(237, 237, 237, 0.08)'
HAIRLINE_FIELD = 'rgba(237, 237, 237, 0.14)'   # input outlines need a bit more

# Semantic, toned to sit inside the ramp — meaning only
POSITIVE       = '#4cc38a'
NEGATIVE       = '#e5484d'
WARNING        = '#e0a84a'
INFO           = '#7aa7d6'

# Warning banner (model weights missing)
WARN_BG        = 'rgba(224, 168, 74, 0.08)'
WARN_BORDER    = 'rgba(224, 168, 74, 0.24)'

# SVG overlay colors (used in image_viewer SVG generation)
SCALE_COLOR    = PRIMARY     # scale-line draw overlay
ROI_COLOR      = NEGATIVE    # ROI exclusion overlay

MONO_STACK     = '"JetBrains Mono", "Cascadia Mono", Consolas, ui-monospace, monospace'
EASE           = 'cubic-bezier(0.22, 1, 0.36, 1)'


def apply_theme() -> None:
    """Apply FiberSight dark theme — Quasar dark mode, graphite ramp, one blue accent.

    All colors are defined as module-level constants above.
    Import constants directly for use outside of CSS (e.g., SVG generation).
    Use the CSS utility classes (fs-*) for NiceGUI widget .classes() calls.
    Use Quasar semantic names (primary, positive …) for props color=.
    """
    ui.colors(
        primary=PRIMARY,
        secondary=RAISED_BG,
        accent=PRIMARY,
        dark=CARD_BG,
        dark_page=PAGE_BG,
        positive=POSITIVE,
        negative=NEGATIVE,
        info=INFO,
        warning=WARNING,
    )
    ui.add_css(f'''
        body {{ color: {TEXT_PRIMARY}; }}

        /* ── Controls: sentence case, no tracking, one radius ───────────── */
        .q-btn, .q-tab {{ text-transform: none; letter-spacing: 0; }}
        .q-btn {{ border-radius: 8px; font-weight: 500;
                  transition: background-color 150ms {EASE}, color 150ms {EASE},
                              transform 120ms {EASE}; }}
        .q-btn:active {{ transform: scale(0.98); }}
        .q-btn--fab {{ border-radius: 10px; padding: 0 20px; min-height: 44px; }}
        .q-btn:focus-visible, .q-tab:focus-visible {{
            outline: 2px solid {PRIMARY}; outline-offset: 2px; }}
        /* Text on the accent: dark ink, not white */
        .bg-primary.text-white {{ color: {ON_PRIMARY} !important; }}

        /* Secondary button: raised surface + hairline, primary text */
        .fs-btn-secondary {{ background: {RAISED_BG} !important; color: {TEXT_PRIMARY} !important;
                             box-shadow: inset 0 0 0 1px {HAIRLINE}; }}
        .fs-btn-secondary:hover {{ background: #2a2a2d !important; }}
        /* Icon-only quiet button */
        .fs-btn-icon {{ color: {TEXT_MUTED} !important; }}
        .fs-btn-icon:hover {{ color: {TEXT_PRIMARY} !important; }}

        /* ── Fields ─────────────────────────────────────────────────────── */
        .q-field--outlined .q-field__control {{ border-radius: 8px; background: {RAISED_BG}; }}
        .q-field--outlined .q-field__control:before {{ border-color: {HAIRLINE_FIELD}; }}
        .q-field__native::placeholder, .q-field__input::placeholder {{
            color: {TEXT_MUTED}; opacity: 1; }}
        .q-field--outlined:hover .q-field__control:before {{ border-color: rgba(237, 237, 237, 0.24); }}

        /* ── Tabs ───────────────────────────────────────────────────────── */
        .fs-tabs {{ border-bottom: 1px solid {HAIRLINE}; color: {TEXT_SECONDARY}; }}
        .fs-tabs .q-tab {{ min-height: 40px; padding: 0 12px; }}
        .fs-tabs .q-tab__label {{ font-size: 14px; font-weight: 500; }}
        .fs-tabs .q-tab__icon {{ font-size: 18px; }}
        .fs-tabs .q-tab--active {{ color: {TEXT_PRIMARY}; }}

        /* ── Chrome borders: hairlines, no shadows ──────────────────────── */
        .q-header, .q-drawer--bordered {{ border-color: {HAIRLINE} !important; }}
        .q-header {{ box-shadow: none !important; }}

        /* ── Sidebar sections ───────────────────────────────────────────── */
        .fs-sidebar-card {{ border-bottom: 1px solid {HAIRLINE}; }}
        .fs-sidebar-card .q-item {{ min-height: 44px; padding: 8px 16px; }}
        .fs-sidebar-card .q-item__label {{ font-size: 14px; font-weight: 500; color: {TEXT_PRIMARY}; }}
        .fs-sidebar-card .q-item__section--avatar {{ min-width: 28px; padding-right: 0; }}
        .fs-sidebar-card .q-item__section--avatar .q-icon {{ font-size: 18px; color: {TEXT_MUTED}; }}
        .fs-sidebar-card .q-expansion-item__content {{ padding: 0 16px 16px 16px; }}

        /* ── Log panel ──────────────────────────────────────────────────── */
        .nicegui-log {{
            background-color: {SIDEBAR_BG} !important;
            font-family: {MONO_STACK} !important;
            font-size: 12px !important;
            line-height: 18px;
            color: {TEXT_SECONDARY} !important;
            padding: 8px 12px !important;
            border: 1px solid {HAIRLINE};
            border-radius: 8px;
        }}

        /* ── Numbers ────────────────────────────────────────────────────── */
        .fs-num  {{ font-variant-numeric: tabular-nums; }}
        .fs-mono {{ font-family: {MONO_STACK}; font-variant-numeric: tabular-nums; }}

        /* ── Text roles ─────────────────────────────────────────────────── */
        .fs-text-primary      {{ color: {PRIMARY}; }}
        .fs-text-normal       {{ color: {TEXT_PRIMARY}; }}
        .fs-text-secondary    {{ color: {TEXT_SECONDARY}; }}
        .fs-text-muted        {{ color: {TEXT_MUTED}; }}
        .fs-text-ok           {{ color: {POSITIVE}; }}
        .fs-text-warn         {{ color: {WARNING}; }}

        /* ── Surfaces ───────────────────────────────────────────────────── */
        .fs-bg-sidebar        {{ background-color: {SIDEBAR_BG}; }}
        .fs-bg-main           {{ background-color: {PAGE_BG}; }}
        .fs-bg-surface        {{ background-color: {CARD_BG}; }}
        .fs-bg-raised         {{ background-color: {RAISED_BG}; }}
        .fs-bg-warn           {{ background-color: {WARN_BG}; }}

        /* ── Borders ────────────────────────────────────────────────────── */
        .fs-border            {{ border-color: {HAIRLINE}; }}
        .fs-border-warn       {{ border-color: {WARN_BORDER}; }}

        /* ── Cards ──────────────────────────────────────────────────────── */
        .fs-card {{ background-color: {CARD_BG}; border: 1px solid {HAIRLINE};
                    border-radius: 12px; box-shadow: none; }}
    ''')
