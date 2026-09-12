from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parent
ORIGINAL_RENDER = PROJECT_ROOT / "tmp/pdfs/original_arch_annotation/original.png"
OUTPUT_DIR = PROJECT_ROOT / "output/pdf"

FONT_REGULAR = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")

INK = "#20252B"
MUTED = "#5E6977"
RED = "#D84A4A"
RED_FILL = "#FFF0F0"
BLUE = "#1769AA"
BLUE_FILL = "#EAF4FF"
GOLD = "#E59B2F"
PAPER = "#F7F8FA"
WHITE = "#FFFFFF"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_BOLD if bold else FONT_REGULAR), size=size)


def rounded_box(
    draw: ImageDraw.ImageDraw,
    bounds: tuple[int, int, int, int],
    fill: str,
    outline: str,
    width: int = 4,
    radius: int = 22,
) -> None:
    draw.rounded_rectangle(bounds, radius=radius, fill=fill, outline=outline, width=width)


def wrapped_lines(draw: ImageDraw.ImageDraw, text: str, used_font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        current = ""
        for character in paragraph:
            candidate = current + character
            if draw.textbbox((0, 0), candidate, font=used_font)[2] <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = character
        if current:
            lines.append(current)
    return lines


def note_card(
    draw: ImageDraw.ImageDraw,
    number: int,
    y: int,
    title: str,
    body: str,
    height: int,
) -> None:
    left, right = 2990, 4260
    rounded_box(draw, (left, y, right, y + height), WHITE, "#CAD1D9", width=3, radius=20)
    draw.ellipse((left + 24, y + 24, left + 92, y + 92), fill=BLUE)
    number_text = str(number)
    number_font = font(34, bold=True)
    bbox = draw.textbbox((0, 0), number_text, font=number_font)
    draw.text(
        (left + 58 - (bbox[2] - bbox[0]) / 2, y + 58 - (bbox[3] - bbox[1]) / 2 - 3),
        number_text,
        fill=WHITE,
        font=number_font,
    )
    draw.text((left + 116, y + 24), title, fill=INK, font=font(31, bold=True))
    body_font = font(23)
    body_lines = wrapped_lines(draw, body, body_font, right - left - 155)
    line_y = y + 73
    for line in body_lines:
        draw.text((left + 116, line_y), line, fill=MUTED, font=body_font)
        line_y += 34


def marker(
    draw: ImageDraw.ImageDraw,
    number: int,
    center: tuple[int, int],
    target: tuple[int, int],
    color: str = BLUE,
) -> None:
    radius = 34
    draw.line((center[0], center[1], target[0], target[1]), fill=color, width=7)
    draw.ellipse(
        (center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius),
        fill=color,
        outline=WHITE,
        width=5,
    )
    number_font = font(33, bold=True)
    text = str(number)
    bbox = draw.textbbox((0, 0), text, font=number_font)
    draw.text(
        (center[0] - (bbox[2] - bbox[0]) / 2, center[1] - (bbox[3] - bbox[1]) / 2 - 3),
        text,
        fill=WHITE,
        font=number_font,
    )


def cross(draw: ImageDraw.ImageDraw, center: tuple[int, int], size: int = 23) -> None:
    x, y = center
    draw.line((x - size, y - size, x + size, y + size), fill=RED, width=9)
    draw.line((x - size, y + size, x + size, y - size), fill=RED, width=9)


def main() -> None:
    original = Image.open(ORIGINAL_RENDER).convert("RGB")
    original.thumbnail((2800, 1575), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (4320, 1900), PAPER)
    canvas.paste(original, (80, 185))
    draw = ImageDraw.Draw(canvas)

    draw.text((80, 42), "基于原图的最小修改标注", fill=INK, font=font(54, bold=True))
    draw.text(
        (80, 112),
        "底图直接引用 model_architecture.pdf；红叉＝删除旧逻辑，蓝色＝新增或替换。",
        fill=MUTED,
        font=font(27),
    )
    draw.text((2990, 70), "只改 6 处，不重排整体版式", fill=BLUE, font=font(34, bold=True))

    source_width, source_height = 3200, 1800
    placed_left, placed_top = 80, 185
    placed_width, placed_height = original.size

    def point(source_x: int, source_y: int) -> tuple[int, int]:
        return (
            placed_left + round(source_x / source_width * placed_width),
            placed_top + round(source_y / source_height * placed_height),
        )

    # 1. Make candidate-pair and heuristic inputs explicit.
    draw.rounded_rectangle(
        (*point(1260, 740), *point(1910, 1000)),
        radius=24,
        outline=BLUE,
        width=8,
    )
    marker(draw, 1, point(1200, 700), point(1370, 770))

    # 2. The structural branch needs an explicit residual node-fusion step.
    draw.rounded_rectangle(
        (*point(1810, 1190), *point(2050, 1450)),
        radius=20,
        outline=BLUE,
        width=8,
    )
    marker(draw, 2, point(2050, 1160), point(1940, 1240))
    draw.line((*point(1150, 1260), *point(1950, 1350)), fill=BLUE, width=7)

    # 3. Delete the incorrect serial dependency between the five-token and nine-token paths.
    cross(draw, point(2173, 960), 25)
    cross(draw, point(2173, 1215), 25)
    marker(draw, 3, point(2250, 945), point(2173, 960), color=RED)
    draw.line((*point(1930, 900), *point(2070, 1080)), fill=BLUE, width=7)
    draw.line((*point(1930, 900), *point(2070, 1325)), fill=BLUE, width=7)

    # 4. Replace the vague SSAF/expert output with explicit expert aggregation.
    draw.rounded_rectangle(
        (*point(2380, 1300), *point(2750, 1560)),
        radius=20,
        outline=BLUE,
        width=8,
    )
    marker(draw, 4, point(2790, 1390), point(2680, 1390))

    # 5. The alpha box must show controlled interpolation, not behave as a prediction by itself.
    draw.rounded_rectangle(
        (*point(2380, 760), *point(2750, 1010)),
        radius=20,
        outline=BLUE,
        width=8,
    )
    marker(draw, 5, point(2800, 870), point(2700, 870))

    # 6. Correct the loss inputs and separate evaluation-only symmetry.
    cross(draw, point(2875, 480), 23)
    cross(draw, point(2875, 1480), 23)
    draw.rounded_rectangle(
        (*point(2780, 760), *point(3120, 1070)),
        radius=20,
        outline=RED,
        width=8,
    )
    marker(draw, 6, point(3090, 1120), point(2950, 1000), color=RED)
    rounded_box(
        draw,
        (*point(2700, 1540), *point(3160, 1740)),
        BLUE_FILL,
        BLUE,
        width=6,
        radius=18,
    )
    draw.text(point(2730, 1570), "Eval only: reverse + logit average", fill=BLUE, font=font(20, bold=True))
    draw.text(point(2770, 1630), "ℓsym=(ℓuv+ℓvu)/2 → sigmoid", fill=BLUE, font=font(20))

    note_card(
        draw,
        1,
        155,
        "明确 Edge Inputs",
        "将 e_uv / Edge Inputs 改为：candidate pair (u,v) + train-only normalized heuristics q̂_uv∈R⁸。图注模型名统一为 EPIC-Fuse。",
        235,
    )
    note_card(
        draw,
        2,
        410,
        "补一个 Node Fusion 小框",
        "在 Bi-SSM Mixer 与 Hˢ 之间写：Node Fusion + Residual；并从 Residual GCN 画一条跳连到该框。Bi-SSM 可改称 short gated mixer。",
        235,
    )
    note_card(
        draw,
        3,
        665,
        "把串联改成并联",
        "删除 Pair tokens→Pair attention→SSAF 两条竖直箭头。Edge Inputs 分成：5-token auxiliary attention U_uv，以及 9-token interaction T_uv（2 blocks）。",
        235,
    )
    note_card(
        draw,
        4,
        920,
        "补全三路 Expert",
        "SSAF 改为 9-token gated state-attention，输出 c_pair、ℓ_pair；另加 residual expert ℓ_res，并写 ℓ_expert=(ℓ_attn+ℓ_pair+ℓ_res)/3。",
        235,
    )
    note_card(
        draw,
        5,
        1175,
        "α 框改为受控融合",
        "在框内写 α_uv=σφ(cᵃ,cˢ,c_pair,b_uv)，并输出 ℓ_uv=(1−α_uv)ℓ_base+α_uvℓ_expert；α 本身不是最终预测。",
        235,
    )
    note_card(
        draw,
        6,
        1430,
        "区分训练与测试",
        "BCE 只接 ℓ_a、ℓ_s、ℓ_uv，删除 ℓ_base/ℓ_expert 直连。最终预测后增加虚线 Eval-only：反转端点、交换 d_u/d_v、平均 logits 后 sigmoid。",
        285,
    )

    draw.text(
        (90, 1818),
        "最小原则：保留原有输入、上下双分支、中央 Edge Inputs、右侧预测区；只改标签、两条错误连线，并增加 3 个小模块。",
        fill=INK,
        font=font(25, bold=True),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / "model_architecture_original_minimal_changes_annotated.png"
    pdf_path = OUTPUT_DIR / "model_architecture_original_minimal_changes_annotated.pdf"
    canvas.save(png_path, dpi=(240, 240))
    canvas.save(pdf_path, "PDF", resolution=240.0, quality=95)


if __name__ == "__main__":
    main()
