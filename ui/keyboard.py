"""
Virtual keyboard component — generates interactive QWERTY HTML.
"""

QWERTY_ROWS = [
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM"),
]

KEYBOARD_CSS = """
<style>
.vkb-container {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
    padding: 12px;
    background: #1a1a2e;
    border-radius: 12px;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
.vkb-row {
    display: flex;
    gap: 5px;
    justify-content: center;
}
.vkb-key {
    width: 38px;
    height: 38px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #16213e;
    color: #e0e0e0;
    border: 1px solid #0f3460;
    border-radius: 6px;
    font-size: 14px;
    font-weight: 600;
    transition: all 0.15s ease;
}
.vkb-key.active {
    background: #e94560;
    color: #ffffff;
    border-color: #e94560;
    box-shadow: 0 0 12px rgba(233, 69, 96, 0.6);
    transform: scale(1.15);
}
.vkb-key.space {
    width: 200px;
    font-size: 12px;
}
.vkb-key.special {
    width: 60px;
    font-size: 11px;
    background: #0f3460;
}
.vkb-key.special.active {
    background: #e94560;
}
</style>
"""


def generate_keyboard_html(active_key: str = "") -> str:
    """
    Generate HTML for a virtual QWERTY keyboard with optional
    highlighted key.

    Parameters
    ----------
    active_key : Single character to highlight (uppercase).

    Returns
    -------
    str : HTML string.
    """
    active_key = active_key.upper() if active_key else ""

    html = KEYBOARD_CSS + '<div class="vkb-container">'

    for row in QWERTY_ROWS:
        html += '<div class="vkb-row">'
        for key in row:
            cls = "vkb-key"
            if key == active_key:
                cls += " active"
            html += f'<div class="{cls}">{key}</div>'
        html += '</div>'

    # Space and special keys row
    html += '<div class="vkb-row">'

    del_cls = "vkb-key special"
    if active_key == "DELETE":
        del_cls += " active"
    html += f'<div class="{del_cls}">DEL</div>'

    space_cls = "vkb-key space"
    if active_key == "SPACE":
        space_cls += " active"
    html += f'<div class="{space_cls}">SPACE</div>'

    enter_cls = "vkb-key special"
    html += f'<div class="{enter_cls}">ENTER</div>'

    html += '</div></div>'
    return html
