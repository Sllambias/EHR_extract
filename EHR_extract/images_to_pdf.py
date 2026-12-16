"""Put N random images from a population CSV in a PDF, one image per page.

python EHR_extract/images_to_pdf.py <population>_train_and_test.csv images.pdf --image-root <folder> --n 20 --one-per CPR_MOR
"""

import argparse
import polars as pl
from pathlib import Path
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description="Put N random images from a population CSV in a PDF, one per page.")
    parser.add_argument("population_csv", type=Path, help="Population written by extract.py")
    parser.add_argument("output_pdf", type=Path, help="PDF to write")
    parser.add_argument("--n", type=int, required=True, help="Number of images")
    parser.add_argument("--column", default="NO_OCR_FILE_PATH", help="Column with the image paths")
    parser.add_argument(
        "--image-root", type=Path, default=Path(), help="Folder the image paths are relative to. Absolute paths are kept"
    )
    parser.add_argument("--one-per", help="Column to pick at most one image per value of, e.g. CPR_MOR")
    parser.add_argument("--seed", type=int, default=42, help="Seed of the random selection")
    return parser.parse_args()


def select_images(population_csv, column, one_per, n, seed):
    """Pick n random rows with different images. Twins share images, so duplicates are dropped first."""
    population = pl.read_csv(population_csv, infer_schema=False)
    images = population.drop_nulls(column).unique(subset=column, keep="first", maintain_order=True)
    if one_per is not None:
        # A random image per value, then a random selection of the values
        images = images.drop_nulls(one_per).sample(fraction=1, shuffle=True, seed=seed)
        images = images.unique(subset=one_per, keep="first", maintain_order=True)
    if n > len(images):
        raise ValueError(f"Asked for {n} images, but {population_csv} only has {len(images)}")
    return images.sample(n, shuffle=True, seed=seed)


def write_pdf(image_paths, output_pdf):
    """Write one page per image, with the page the size of the image."""
    pages = []
    for image_path in image_paths:
        with Image.open(image_path) as image:
            page = image.convert("RGB")
        page.info.clear()  # only the pixels go in the PDF, no metadata from the image file
        pages.append(page)
    pages[0].save(output_pdf, format="PDF", save_all=True, append_images=pages[1:], quality=95)


def main():
    args = parse_args()
    images = select_images(args.population_csv, args.column, args.one_per, args.n, args.seed)
    args.output_pdf.parent.mkdir(parents=True, exist_ok=True)
    write_pdf([args.image_root / path for path in images[args.column]], args.output_pdf)

    # The row behind each page
    pages_csv = args.output_pdf.with_suffix(".csv")
    images.with_row_index("PAGE", offset=1).write_csv(pages_csv)
    print(f"Wrote {len(images)} images to {args.output_pdf} and their rows to {pages_csv}")


if __name__ == "__main__":
    main()
