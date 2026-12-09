#!/usr/bin/env python3
"""Overlay Silex (2x3090 UD-IQ4_XS, 2x3090 True Q8_0, 1x3090 UD-IQ4_XS) on @vinrambone's Pareto chart."""
import argparse
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


# Exact calibrated log-log gridline mapping (measured on 1600x2000 base chart):
# x: $1k -> 499.0, $10k -> 1064.0 (565.0 px/decade)
# y: 1000 -> 302.0, 100 -> 1153.0 (851.0 px/decade)
def x_of(cost_usd: float) -> float:
    return 499.0 + 565.0 * math.log10(cost_usd / 1000.0)


def y_of(tps: float) -> float:
    return 302.0 + 851.0 * math.log10(1000.0 / tps)


def load_font(size: int, style: str = "regular"):
    mac_font = Path("/System/Library/Fonts/HelveticaNeue.ttc")
    if mac_font.is_file():
        idx = {"regular": 0, "bold": 1, "italic": 2, "medium": 10}[style]
        return ImageFont.truetype(str(mac_font), size, index=idx)
    linux_fonts = {
        "bold": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "medium": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "regular": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "italic": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
    }
    p = Path(linux_fonts[style])
    if p.is_file():
        return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def draw_diamond(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float,
                 fill, outline="#FFFFFF", width: float = 3.0):
    pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
    draw.polygon(pts, fill=fill)
    draw.line(pts + [pts[0]], fill=outline, width=int(round(width)), joint="curve")


def draw_card(draw: ImageDraw.ImageDraw, box, accent_color, border_color,
              bg_color, radius: int, border_w: int, stripe_w: int, S: int):
    x0, y0, x1, y1 = [int(v * S) for v in box]
    sh = 3 * S
    draw.rounded_rectangle([x0 + sh, y0 + sh, x1 + sh, y1 + sh],
                           radius=radius * S, fill=(15, 23, 42, 26))
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius * S,
                           fill=bg_color, outline=border_color, width=border_w * S)
    draw.rounded_rectangle([x0, y0, x0 + stripe_w * S, y1],
                           radius=min(radius, stripe_w) * S, fill=accent_color)
    draw.rectangle([x0 + (stripe_w // 2) * S, y0 + border_w * S,
                    x0 + stripe_w * S, y1 - border_w * S], fill=accent_color)


def main():
    ap = argparse.ArgumentParser(description="Generate Silex Pareto chart overlay")
    ap.add_argument("--base", required=True, help="Path to @vinrambone base chart image (1600x2000)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "cost-vs-speed-silex-overlay.png"))
    args = ap.parse_args()

    base = Image.open(args.base).convert("RGBA")
    W, H = base.size

    S = 3
    ov = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Hardware cost x-coords aligned with @vinrambone's chart (2x3090 ~$3.5k, 1x3090 ~$1.72k)
    x_2gpu = 806.9
    x_1gpu = 632.1

    # Measured decode speeds on identical strata_code_cpp_512 benchmark (512-tok fresh C++ code):
    #   2x 3090 UD-IQ4_XS: 510.9 tok/s (524-545 think, 652 HTTP code, 820 copy-edit)
    #   2x 3090 True Q8_0: 419.8 tok/s (462 M2B code, 437 HTTP, 755 copy-edit, 256K KV)
    #   1x 3090 UD-IQ4_XS: 380.1 tok/s (380 think, 596-696 copy-edit, GPU 0 idle)
    y_q4_2gpu = y_of(510.9)
    y_q8_2gpu = y_of(419.8)
    y_q4_1gpu = y_of(380.1)
    y_q4_think = y_of(545.1)

    MAG_DARK  = (157, 23, 77, 255)
    MAG_MAIN  = (219, 39, 119, 255)
    MAG_BG    = (255, 248, 252, 248)
    PURP_DARK = (91, 33, 182, 255)
    PURP_MAIN = (109, 40, 217, 255)
    TEAL_DARK = (15, 118, 110, 255)
    TEAL_MAIN = (13, 148, 136, 255)
    WHITE_BG  = (255, 255, 255, 246)
    TEXT_MAIN = (17, 24, 39, 255)
    TEXT_MUT  = (75, 85, 99, 255)

    # --- 1. Leader lines ---
    d.line([
        (908 * S, 412 * S),
        (908 * S, y_q4_2gpu * S),
        (x_2gpu * S, y_q4_2gpu * S),
    ], fill=(219, 39, 119, 235), width=int(2.6 * S), joint="curve")

    for yy in range(int(y_q4_think * S), int(y_q4_2gpu * S), 7 * S):
        d.line([(x_2gpu * S, yy), (x_2gpu * S, min(yy + 4 * S, int(y_q4_2gpu * S)))],
               fill=(219, 39, 119, 185), width=int(2.2 * S))

    d.line([
        (886 * S, 514 * S),
        (886 * S, y_q8_2gpu * S),
        (x_2gpu * S, y_q8_2gpu * S),
    ], fill=(109, 40, 217, 210), width=int(2.0 * S), joint="curve")

    d.line([
        (475 * S, 514 * S),
        (475 * S, 532 * S),
        (x_1gpu * S, 532 * S),
        (x_1gpu * S, y_q4_1gpu * S),
    ], fill=(13, 148, 136, 220), width=int(2.2 * S), joint="curve")

    # --- 2. Callout Cards ---
    f_h1   = load_font(21 * S, "bold")
    f_h2   = load_font(17 * S, "medium")
    f_h3   = load_font(14 * S, "regular")
    f_sub1 = load_font(16 * S, "bold")
    f_sub2 = load_font(14 * S, "medium")
    f_sub3 = load_font(13 * S, "regular")
    f_pill = load_font(12 * S, "bold")

    hero_box = (186, 306, 918, 412)
    draw_card(d, hero_box, MAG_MAIN, MAG_MAIN, MAG_BG,
              radius=10, border_w=3, stripe_w=8, S=S)
    tx = (hero_box[0] + 22) * S
    d.text((tx, (hero_box[1] + 11) * S),
           "2× RTX 3090 · Silex (SM86 CUDA Engine) · UD-IQ4_XS",
           font=f_h1, fill=MAG_DARK)
    d.text((tx, (hero_box[1] + 43) * S),
           "511 tok/s fresh code · 524–545 think · 652 HTTP code · 820 copy-edit",
           font=f_h2, fill=TEXT_MAIN)
    d.text((tx, (hero_box[1] + 73) * S),
           "Breaks 500 tok/s on $3.5k 2×3090 · Beats 5090 NInfer (500) & 2×5080 Basalt (461) · 5/5 quality",
           font=f_h3, fill=TEXT_MUT)

    teal_box = (186, 424, 534, 514)
    draw_card(d, teal_box, TEAL_MAIN, (13, 148, 136, 210), WHITE_BG,
              radius=8, border_w=2, stripe_w=6, S=S)
    gx = (teal_box[0] + 18) * S
    d.text((gx, (teal_box[1] + 10) * S),
           "1× RTX 3090 · Silex · UD-IQ4_XS",
           font=f_sub1, fill=TEAL_DARK)
    d.text((gx, (teal_box[1] + 35) * S),
           "380 code · 380 think · 596–696 edit",
           font=f_sub2, fill=TEXT_MAIN)
    d.text((gx, (teal_box[1] + 59) * S),
           "Beats Strata 1×3090 (+18–26%) · GPU 0 idle",
           font=f_sub3, fill=TEXT_MUT)

    purp_box = (548, 424, 896, 514)
    draw_card(d, purp_box, PURP_MAIN, (109, 40, 217, 210), WHITE_BG,
              radius=8, border_w=2, stripe_w=6, S=S)
    px = (purp_box[0] + 18) * S
    d.text((px, (purp_box[1] + 10) * S),
           "2× RTX 3090 · Silex · True Q8_0",
           font=f_sub1, fill=PURP_DARK)
    d.text((px, (purp_box[1] + 35) * S),
           "420 code · 462 M2B · 437 HTTP · 755 edit",
           font=f_sub2, fill=TEXT_MAIN)
    d.text((px, (purp_box[1] + 59) * S),
           "Matches 5090 Strata (419) in 8-bit · 256K KV",
           font=f_sub3, fill=TEXT_MUT)

    cr_box = (1016, 314, 1314, 366)
    d.rounded_rectangle([v * S for v in cr_box], radius=6 * S,
                        fill=(255, 255, 255, 240), outline=(148, 163, 184, 210), width=int(1.5 * S))
    f_cr1 = load_font(14 * S, "bold")
    f_cr2 = load_font(13 * S, "regular")
    d.text(((cr_box[0] + 14) * S, (cr_box[1] + 8) * S),
           "Overlay: Silex (silex-sm86-3090)", font=f_cr1, fill=TEXT_MAIN)
    d.text(((cr_box[0] + 14) * S, (cr_box[1] + 29) * S),
           "Base chart by @vinrambone", font=f_cr2, fill=TEXT_MUT)

    # --- 3. Markers & Crisp Inline Pills ---
    draw_diamond(d, x_1gpu * S, y_q4_1gpu * S, 14.0 * S, (13, 148, 136, 48), (13, 148, 136, 0), 1)
    draw_diamond(d, x_1gpu * S, y_q4_1gpu * S, 10.5 * S, TEAL_MAIN, (255, 255, 255, 255), 2.5 * S)
    pb1 = (570, int(y_q4_1gpu - 36), 626, int(y_q4_1gpu - 15))
    d.rounded_rectangle([v * S for v in pb1], radius=5 * S, fill=TEAL_MAIN)
    d.text(((pb1[0] + 7) * S, (pb1[1] + 3) * S), "380 t/s", font=f_pill, fill=(255, 255, 255, 255))

    draw_diamond(d, x_2gpu * S, y_q8_2gpu * S, 10.5 * S, PURP_MAIN, (255, 255, 255, 255), 2.5 * S)
    pb2 = (892, int(y_q8_2gpu - 11), 948, int(y_q8_2gpu + 10))
    d.rounded_rectangle([v * S for v in pb2], radius=5 * S, fill=PURP_MAIN)
    d.text(((pb2[0] + 7) * S, (pb2[1] + 3) * S), "420 t/s", font=f_pill, fill=(255, 255, 255, 255))

    draw_diamond(d, x_2gpu * S, y_q4_think * S, 6.5 * S, (219, 39, 119, 210), (255, 255, 255, 255), 1.8 * S)
    draw_diamond(d, x_2gpu * S, y_q4_2gpu * S, 16.0 * S, (219, 39, 119, 52), (219, 39, 119, 0), 1)
    draw_diamond(d, x_2gpu * S, y_q4_2gpu * S, 11.5 * S, MAG_MAIN, (255, 255, 255, 255), 2.8 * S)
    pb3 = (892, int(y_q4_2gpu - 10), 948, int(y_q4_2gpu + 11))
    d.rounded_rectangle([v * S for v in pb3], radius=5 * S, fill=MAG_MAIN)
    d.text(((pb3[0] + 7) * S, (pb3[1] + 3) * S), "511 t/s", font=f_pill, fill=(255, 255, 255, 255))
    pb4 = (816, int(y_q4_think - 11), 896, int(y_q4_think + 9))
    d.rounded_rectangle([v * S for v in pb4], radius=5 * S, fill=(255, 248, 252, 245), outline=MAG_MAIN, width=int(1.4 * S))
    d.text(((pb4[0] + 6) * S, (pb4[1] + 2) * S), "545 think", font=f_pill, fill=MAG_DARK)

    ov_small = ov.resize((W, H), Image.Resampling.LANCZOS)
    out = Image.alpha_composite(base, ov_small).convert("RGB")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path, format="PNG", optimize=True)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
