"""Draw the library map in light and dark. Run from the repository root."""

from pathlib import Path

THEMES = {
    "light": dict(surface="#fcfcfb", panel="#f4f3ef", ink="#0b0b0b", ink2="#52514e",
                  line="#c3c2b7", blue="#2a78d6", orange="#eb6834"),
    "dark": dict(surface="#1a1a19", panel="#232322", ink="#ffffff", ink2="#c3c2b7",
                 line="#383835", blue="#3987e5", orange="#d95926"),
}
SANS = 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'

LAYERS = [
    ("Core", ["Linear", "Flatten", "7 activations", "MSE, cross-entropy"]),
    ("Regularisation", ["BatchNorm 1d / 2d", "LayerNorm 1d / 2d", "Dropout 1d / 2d"]),
    ("Convolution", ["Conv 1d / 2d", "ConvTranspose 1d / 2d", "Max and mean pooling",
                     "Up / downsampling"]),
    ("Sequences", ["RNN cell", "GRU cell", "CTC loss"]),
    ("Attention", ["Scaled dot-product", "Multi-head", "Grouped-query", "Multi-query"]),
]
ENGINE = [
    ("Tape", ["Records each operation,", "replays it in reverse"]),
    ("Gradient buffer", ["Adds up gradients when", "one array has many uses"]),
    ("Primitives", ["Backward rules with", "broadcasting support"]),
    ("Layers", ["Linear, activations,", "losses, Conv 1d / 2d"]),
    ("gradcheck", ["Compares gradients with", "finite differences"]),
]


def draw(t):
    out = []

    def text(x, y, s, size=13, fill=t["ink"], weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>')

    def box(x, y, w, h, fill, stroke, width=1):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" '
                   f'stroke="{stroke}" stroke-width="{width}"/>')

    def band(y, h, colour, title, subtitle, columns):
        box(24, y, 912, h, "none", colour, 1.5)
        text(42, y + 28, title, 15, colour, 700)
        text(918, y + 28, subtitle, 13, t["ink2"], anchor="end")
        for i, (name, lines) in enumerate(columns):
            x = 42 + i * 177
            box(x, y + 44, 168, h - 62, t["panel"], t["line"])
            text(x + 12, y + 67, name, 13.5, t["ink"], 600)
            for j, line in enumerate(lines):
                text(x + 12, y + 90 + j * 20, line, 12.5, t["ink2"])

    band(24, 176, t["blue"], "mytorch.nn",
         "every layer has a hand-derived backward()", LAYERS)
    band(216, 136, t["orange"], "mytorch.autograd",
         "backward pass derived from the recorded forward pass", ENGINE)

    # Both APIs feed the same optimizers.
    out.append(f'<path d="M480 352V376" stroke="{t["ink2"]}" stroke-width="1.5" fill="none"/>')
    out.append(f'<path d="M475 372L480 380L485 372Z" fill="{t["ink2"]}"/>')
    box(24, 382, 912, 48, t["panel"], t["line"])
    text(42, 411, "mytorch.optim", 15, t["ink"], 700)
    text(480, 411, "SGD with momentum  ·  Adam  ·  AdamW", 13, t["ink"], anchor="middle")
    text(918, 411, "shared by both APIs", 13, t["ink2"], anchor="end")

    return (f"<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 960 454\" "
            f"font-family='{SANS}'>"
            f'<rect width="960" height="454" rx="12" fill="{t["surface"]}"/>'
            + "".join(out) + "</svg>\n")


if __name__ == "__main__":
    assets = Path(__file__).resolve().parent.parent / "assets"
    assets.mkdir(exist_ok=True)
    for name, theme in THEMES.items():
        (assets / f"library-map-{name}.svg").write_text(draw(theme), encoding="utf-8")
