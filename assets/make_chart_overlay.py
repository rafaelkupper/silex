#!/usr/bin/env python3
"""Overlay Silex (2x3090 NVFP4+FP8 / UD-IQ4_XS, 1x3090, 2x3090 True Q8_0) on @vinrambone's Pareto chart."""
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

    # Latest verified 5-run mean decode speeds on identical strata_code_cpp_512 (stock 370W/350W):
    #   2x 3090 NVFP4+FP8 (128K): 566.9 tok/s mean (597.8 peak, 487 real coding, 835 edit, 1,109 B=16)
    #   2x 3090 UD-IQ4_XS (128K): 547.3 tok/s mean (576.2 peak, 483 real coding, 552 think, 821 edit)
    #   1x 3090 NVFP4/IQ4  (64K): 468.1 tok/s mean (482.3 peak, 422 real coding, 474 think, 712 edit)
    #   2x 3090 True Q8_0  (64K): 445.4 tok/s mean (456.5 peak, 397 real coding, 476 think, 738 edit)
    y_q4_2gpu = y_of(566.9)
    y_q4_peak = y_of(597.8)
    y_q4_1gpu = y_of(468.1)
    y_q8_2gpu = y_of(445.4)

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

    # --- 1. Callout Card Boxes (kept cleanly left of x_2gpu=806.9 so 598/567 markers sit in open space) ---
    hero_box = (186, 306, 762, 408)
    teal_box = (186, 420, 468, 510)
    purp_box = (480, 420, 762, 510)

    # --- 2. Leader Lines ---
    # Hero -> 2x 3090 NVFP4+FP8 (567 mean / 598 peak)
    d.line([
        (hero_box[2] * S, 358 * S),
        (x_2gpu * S, 358 * S),
        (x_2gpu * S, y_q4_peak * S),
    ], fill=(219, 39, 119, 235), width=int(2.6 * S), joint="curve")

    for yy in range(int(y_q4_peak * S), int(y_q4_2gpu * S), 6 * S):
        d.line([(x_2gpu * S, yy), (x_2gpu * S, min(yy + 3 * S, int(y_q4_2gpu * S)))],
               fill=(219, 39, 119, 210), width=int(2.2 * S))

    # Purple -> 2x 3090 True Q8_0 (445 mean): route cleanly around right of 567/598 pills so zero base labels are crossed
    d.line([
        (purp_box[2] * S, 464 * S),
        (916 * S, 464 * S),
        (916 * S, y_q8_2gpu * S),
        (x_2gpu * S, y_q8_2gpu * S),
    ], fill=(109, 40, 217, 210), width=int(2.0 * S), joint="curve")

    # Teal -> 1x 3090 (468 mean)
    d.line([
        (420 * S, teal_box[3] * S),
        (420 * S, 536 * S),
        (x_1gpu * S, 536 * S),
        (x_1gpu * S, y_q4_1gpu * S),
    ], fill=(13, 148, 136, 220), width=int(2.2 * S), joint="curve")

    # --- 3. Callout Cards ---
    f_h1   = load_font(19 * S, "bold")
    f_h2   = load_font(15.5 * S, "medium")
    f_h3   = load_font(13 * S, "regular")
    f_sub1 = load_font(14.5 * S, "bold")
    f_sub2 = load_font(13 * S, "medium")
    f_sub3 = load_font(12 * S, "regular")
    f_pill = load_font(12 * S, "bold")

    draw_card(d, hero_box, MAG_MAIN, MAG_MAIN, MAG_BG,
              radius=10, border_w=3, stripe_w=8, S=S)
    tx = (hero_box[0] + 20) * S
    d.text((tx, (hero_box[1] + 11) * S),
           "2× RTX 3090 · Silex (SM86) · NVFP4+FP8 / IQ4_XS",
           font=f_h1, fill=MAG_DARK)
    d.text((tx, (hero_box[1] + 41) * S),
           "567 C++ LRU (598 pk) · 487 real-code · 552 think · 835 edit",
           font=f_h2, fill=TEXT_MAIN)
    d.text((tx, (hero_box[1] + 70) * S),
           "5-run avg @ 128K ctx · Beats 5090 think (510) & 2×5080 (461) · 0-KL",
           font=f_h3, fill=TEXT_MUT)

    draw_card(d, teal_box, TEAL_MAIN, (13, 148, 136, 210), WHITE_BG,
              radius=8, border_w=2, stripe_w=6, S=S)
    gx = (teal_box[0] + 15) * S
    d.text((gx, (teal_box[1] + 10) * S),
           "1× RTX 3090 · NVFP4 / IQ4",
           font=f_sub1, fill=TEAL_DARK)
    d.text((gx, (teal_box[1] + 35) * S),
           "468 code · 474 think · 422 4K",
           font=f_sub2, fill=TEXT_MAIN)
    d.text((gx, (teal_box[1] + 59) * S),
           "Beats 5090 Strata (419) · 9/9 vs Strata",
           font=f_sub3, fill=TEXT_MUT)

    draw_card(d, purp_box, PURP_MAIN, (109, 40, 217, 210), WHITE_BG,
              radius=8, border_w=2, stripe_w=6, S=S)
    px = (purp_box[0] + 15) * S
    d.text((px, (purp_box[1] + 10) * S),
           "2× RTX 3090 · True Q8_0",
           font=f_sub1, fill=PURP_DARK)
    d.text((px, (purp_box[1] + 35) * S),
           "445 code · 476 think · 397 4K",
           font=f_sub2, fill=TEXT_MAIN)
    d.text((px, (purp_box[1] + 59) * S),
           "Beats 5090 Strata (419) in 8-bit · 256K",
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

    # --- 4. Markers & Crisp Inline Pills ---
    # 1x 3090 (468 t/s)
    draw_diamond(d, x_1gpu * S, y_q4_1gpu * S, 14.0 * S, (13, 148, 136, 48), (13, 148, 136, 0), 1)
    draw_diamond(d, x_1gpu * S, y_q4_1gpu * S, 10.5 * S, TEAL_MAIN, (255, 255, 255, 255), 2.5 * S)
    pb1 = (554, int(y_q4_1gpu - 11), 614, int(y_q4_1gpu + 10))
    d.rounded_rectangle([v * S for v in pb1], radius=5 * S, fill=TEAL_MAIN)
    d.text(((pb1[0] + 8) * S, (pb1[1] + 3) * S), "468 t/s", font=f_pill, fill=(255, 255, 255, 255))

    # 2x 3090 True Q8_0 (445 t/s)
    draw_diamond(d, x_2gpu * S, y_q8_2gpu * S, 10.5 * S, PURP_MAIN, (255, 255, 255, 255), 2.5 * S)
    pb2 = (892, int(y_q8_2gpu - 11), 952, int(y_q8_2gpu + 10))
    d.rounded_rectangle([v * S for v in pb2], radius=5 * S, fill=PURP_MAIN)
    d.text(((pb2[0] + 8) * S, (pb2[1] + 3) * S), "445 t/s", font=f_pill, fill=(255, 255, 255, 255))

    # 2x 3090 NVFP4+FP8 (567 t/s mean, 598 peak)
    draw_diamond(d, x_2gpu * S, y_q4_peak * S, 6.5 * S, (219, 39, 119, 215), (255, 255, 255, 255), 1.8 * S)
    draw_diamond(d, x_2gpu * S, y_q4_2gpu * S, 16.0 * S, (219, 39, 119, 52), (219, 39, 119, 0), 1)
    draw_diamond(d, x_2gpu * S, y_q4_2gpu * S, 11.5 * S, MAG_MAIN, (255, 255, 255, 255), 2.8 * S)

    pb4 = (824, int(y_q4_peak - 16), 904, int(y_q4_peak + 4))
    d.rounded_rectangle([v * S for v in pb4], radius=5 * S, fill=(255, 248, 252, 248), outline=MAG_MAIN, width=int(1.4 * S))
    d.text(((pb4[0] + 7) * S, (pb4[1] + 2) * S), "598 peak", font=f_pill, fill=MAG_DARK)

    pb3 = (824, int(y_q4_2gpu - 7), 884, int(y_q4_2gpu + 14))
    d.rounded_rectangle([v * S for v in pb3], radius=5 * S, fill=MAG_MAIN)
    d.text(((pb3[0] + 8) * S, (pb3[1] + 3) * S), "567 t/s", font=f_pill, fill=(255, 255, 255, 255))

    ov_small = ov.resize((W, H), Image.Resampling.LANCZOS)
    out = Image.alpha_composite(base, ov_small).convert("RGB")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path, format="PNG", optimize=True)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
