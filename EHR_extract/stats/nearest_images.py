import hydra
import logging
import polars as pl
from dotenv import load_dotenv
from EHR_extract.utils.image_coverage import add_image_category, load_images, load_population, pair_with_images
from EHR_extract.utils.paths import get_config_path
from EHR_extract.utils.utils import RecursiveSearchpathPlugin
from hydra.core.plugins import Plugins
from omegaconf import DictConfig

load_dotenv()
Plugins.instance().register(RecursiveSearchpathPlugin)


def log_day_bins(days, breaks):
    """Log how many children have their nearest image in each bin of days."""
    bins = days.cut(breaks, include_breaks=True).struct.unnest()
    counts = bins.group_by("breakpoint", "category").len().sort("breakpoint")
    for row in counts.iter_rows(named=True):
        logging.info(f"  {row['category']} days: {row['len']}")


@hydra.main(
    config_path=get_config_path(),
    config_name="default",
    version_base="1.2",
)
def main(cfg: DictConfig) -> None:
    invalid_ids = list(cfg.invalid_ids)
    population = load_population(cfg.population, invalid_ids, strict=cfg.strict)
    images = load_images(cfg.imaging_table, invalid_ids)

    pairs = pair_with_images(population, images)
    population = add_image_category(population, images, pairs)
    in_pregnancy = pairs.filter(pl.col("DAYS_FROM_PREGNANCY") == 0)
    outside_children = population.filter(pl.col("IMAGE_CATEGORY") == "images only outside pregnancy")
    outside = pairs.join(outside_children.select("CPR_BARN"), on="CPR_BARN", how="semi")

    nearest = outside.sort(pl.col("DAYS_FROM_PREGNANCY").abs(), "STUDY_DATE")
    nearest = nearest.unique(subset="CPR_BARN", keep="first", maintain_order=True)
    image_counts = outside.group_by("CPR_BARN").agg(
        N_IMAGES_BEFORE_PREGNANCY=(pl.col("DAYS_FROM_PREGNANCY") < 0).sum(),
        N_IMAGES_AFTER_BIRTH=(pl.col("DAYS_FROM_PREGNANCY") > 0).sum(),
    )
    # The other children's pregnancies are the only ones that can hold the nearest image
    sibling_dates = in_pregnancy.select("CPR_MOR", "STUDY_DATE").unique().with_columns(IN_SIBLING_PREGNANCY=pl.lit(True))
    nearest = nearest.join(image_counts, on="CPR_BARN")
    nearest = nearest.join(sibling_dates, on=["CPR_MOR", "STUDY_DATE"], how="left")
    nearest = nearest.with_columns(pl.col("IN_SIBLING_PREGNANCY").fill_null(False))
    nearest = nearest.select(
        "CPR_BARN",
        "CPR_MOR",
        "BIRTHDAY",
        "GA",
        "PREGNANCY_START",
        pl.col("STUDY_DATE").alias("NEAREST_STUDY_DATE"),
        pl.col("DAYS_FROM_PREGNANCY").alias("NEAREST_DAYS"),
        pl.col("IN_SIBLING_PREGNANCY").alias("NEAREST_IN_SIBLING_PREGNANCY"),
        pl.col("FILE_PATH").alias("NEAREST_FILE_PATH"),
        "N_IMAGES_BEFORE_PREGNANCY",
        "N_IMAGES_AFTER_BIRTH",
    )

    logging.info(f"Children in the population: {population.height}")
    for row in population.group_by("IMAGE_CATEGORY").len().sort("IMAGE_CATEGORY").iter_rows(named=True):
        logging.info(f"{row['IMAGE_CATEGORY']}: {row['len']}")
    logging.info(f"Of the {nearest.height} children with images only outside pregnancy:")
    logging.info(f"  nearest image before pregnancy: {nearest.filter(pl.col('NEAREST_DAYS') < 0).height}")
    logging.info(f"  nearest image after birth: {nearest.filter(pl.col('NEAREST_DAYS') > 0).height}")
    logging.info(f"  nearest image in a sibling's pregnancy: {nearest['NEAREST_IN_SIBLING_PREGNANCY'].sum()}")
    logging.info("Days from the pregnancy to the nearest image (negative: before, positive: after birth):")
    log_day_bins(nearest.get_column("NEAREST_DAYS"), list(cfg.nearest_days_breaks))
    nearest.sort("CPR_MOR", "BIRTHDAY").write_csv(cfg.paths.nearest_images_save_path)


if __name__ == "__main__":
    main()
