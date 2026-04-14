from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def make_image_grid(
    image_paths: list[str],
    labels: list[str],
    output_path: str,
    columns: int = 4,
    cell_size: int = 512,
    label_height: int = 28,
) -> None:
    if not image_paths:
        return

    rows = (len(image_paths) + columns - 1) // columns
    canvas = Image.new(
        "RGB",
        (columns * cell_size, rows * (cell_size + label_height)),
        color=(245, 245, 245),
    )
    draw = ImageDraw.Draw(canvas)

    for idx, image_path in enumerate(image_paths):
        image = Image.open(image_path).convert("RGB").resize((cell_size, cell_size))
        row = idx // columns
        col = idx % columns
        x = col * cell_size
        y = row * (cell_size + label_height)
        canvas.paste(image, (x, y))
        draw.text((x + 4, y + cell_size + 4), labels[idx], fill=(0, 0, 0))

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
