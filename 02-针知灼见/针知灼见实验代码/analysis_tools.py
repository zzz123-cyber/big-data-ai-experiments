from pathlib import Path
from PIL import Image
import numpy as np


def make_strip(paths, crop, output, scale=2):
    """Create a horizontal visual inspection strip from selected image regions."""
    crops = []
    for path in paths:
        with Image.open(path) as image:
            region = image.crop(crop)
            crops.append(region.resize((region.width * scale, region.height * scale)))
    result = Image.new("RGB", (sum(image.width for image in crops), crops[0].height))
    x = 0
    for image in crops:
        result.paste(image, (x, 0))
        x += image.width
    result.save(output)


def make_edge_strip(paths, crop, output, scale=4):
    """Visualize local luminance gradients to make the needle line easier to inspect."""
    crops = []
    for path in paths:
        with Image.open(path) as image:
            rgb = np.asarray(image.crop(crop).convert("RGB"), dtype=np.float64)
        grey = rgb @ np.array([0.299, 0.587, 0.114])
        dx = np.zeros_like(grey)
        dy = np.zeros_like(grey)
        dx[:, 1:] = np.abs(np.diff(grey, axis=1))
        dy[1:, :] = np.abs(np.diff(grey, axis=0))
        edge = np.clip((dx + dy) * 4.0, 0, 255).astype(np.uint8)
        rendered = Image.fromarray(edge).resize(
            (edge.shape[1] * scale, edge.shape[0] * scale), Image.Resampling.NEAREST
        ).convert("RGB")
        crops.append(rendered)
    result = Image.new("RGB", (sum(image.width for image in crops), crops[0].height))
    x = 0
    for image in crops:
        result.paste(image, (x, 0))
        x += image.width
    result.save(output)


if __name__ == "__main__":
    root = Path(__file__).parent
    make_strip(
        [root / "test" / "images" / f"{frame}.jpg" for frame in (300, 350, 400, 450, 499)],
        (950, 350, 1250, 650),
        root / "needle_crops_test.png",
    )
