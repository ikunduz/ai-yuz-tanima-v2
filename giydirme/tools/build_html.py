"""Fills wrap_template.html with the inline SVG artwork and writes one HTML file per variant."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


def inline_svg(name: str) -> str:
    text = (ASSETS / name).read_text()
    text = re.sub(r"<\?xml[^>]*\?>", "", text)
    return text.strip()


VARIANTS = {
    # name: (body classes, BDM logo, EBB logo)
    "koyu": ("", "bdm_logo_negative.svg", "assets/ebb_yatay_beyaz.png"),
    "koyu_kilavuz": ("show-guide", "bdm_logo_negative.svg", "assets/ebb_yatay_beyaz.png"),
    "acik": ("light", "bdm_logo_color.svg", "assets/ebb_yatay_renkli.png"),
}

template = (ROOT / "wrap_template.html").read_text()
network = inline_svg("bg_network.svg")
hero = inline_svg("hero.svg")
wanted = sys.argv[1:] or list(VARIANTS)
for name in wanted:
    theme, bdm, ebb = VARIANTS[name]
    html = (
        template.replace("{{THEME}}", theme)
        .replace("{{NETWORK}}", network)
        .replace("{{HERO}}", hero)
        .replace("{{BDM_LOGO}}", inline_svg(bdm))
        .replace("{{EBB_LOGO}}", ebb)
    )
    out = ROOT / f"giydirme_{name}.html"
    out.write_text(html)
    print(out.name)
