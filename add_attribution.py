from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import shutil

BASE_DIR = Path(__file__).resolve().parent

FOLDERS = [
    BASE_DIR / "outputs",
    BASE_DIR / "screenshots"
]

BACKUP_DIR = BASE_DIR / "image_backup"

ATTRIBUTION = [
    "Contains information derived from the Vehicle dataset",
    "Source: Nehal Birla and collaborators | Kaggle",
    "kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho",
    "Database: ODbL v1.0 | Contents: DbCL v1.0",
    "opendatacommons.org/licenses/odbl/1-0/",
    "opendatacommons.org/licenses/dbcl/1-0/"
]

count = 0

for folder in FOLDERS:

    for path in folder.rglob("*"):

        if path.suffix.lower() not in {
            ".png", ".jpg", ".jpeg"
        }:
            continue

        backup_path = (
            BACKUP_DIR / path.relative_to(BASE_DIR)
        )

        # Prevent duplicate attribution
        if backup_path.exists():
            print(f"Skipped: {path.name}")
            continue

        # Preserve original image
        backup_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        shutil.copy2(path, backup_path)

        with Image.open(path) as original:
            image = original.convert("RGB")

        width, height = image.size

        font_size = max(12, int(width * 0.016))

        try:
            font = ImageFont.truetype(
                "arial.ttf", font_size
            )
        except OSError:
            font = ImageFont.load_default(
                size=font_size
            )

        # Ensure all attribution lines fit
        while max(
            font.getlength(line)
            for line in ATTRIBUTION
        ) > width * 0.94:
            font_size -= 1
            font = ImageFont.load_default(
                size=font_size
            )

        line_height = int(font_size * 1.5)
        footer_height = (
            line_height * len(ATTRIBUTION) + 30
        )

        result = Image.new(
            "RGB",
            (width, height + footer_height),
            "#F1F5F9"
        )

        result.paste(image, (0, 0))

        draw = ImageDraw.Draw(result)

        draw.line(
            [(0, height), (width, height)],
            fill="#CBD5E1",
            width=2
        )

        y = height + 15

        for line in ATTRIBUTION:

            draw.text(
                (width // 2, y),
                line,
                font=font,
                fill="#334155",
                anchor="mt"
            )

            y += line_height

        if path.suffix.lower() in {".jpg", ".jpeg"}:
            result.save(path, quality=95)
        else:
            result.save(path)

        count += 1
        print(f"Updated: {path.name}")

print("=" * 50)
print(f"Successfully updated {count} images.")
print("Original images preserved in image_backup/")
print("=" * 50)