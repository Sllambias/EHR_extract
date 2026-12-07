import hydra
import logging
import polars as pl
from dotenv import load_dotenv
from EHR_extract.utils.paths import get_config_path
from EHR_extract.utils.utils import (
    RecursiveSearchpathPlugin,
    deduplicate_on_key,
    load_table,
    merge_composed_population_tables,
    merge_population_tables,
)
from hydra.core.plugins import Plugins
from omegaconf import DictConfig

load_dotenv()
Plugins.instance().register(RecursiveSearchpathPlugin)


def load_population(population_cfg, invalid_ids, strict=True):
    """The population as extract.py loads it, with the pregnancy window parsed as in match_images_with_child."""
    population = merge_population_tables(population_cfg.tables, pl.DataFrame(), strict=strict)
    population = merge_composed_population_tables(population, population_cfg.population_key, population_cfg.composed_tables)
    population = deduplicate_on_key(population, population_key=population_cfg.deduplication_key)
    population = population.filter(~pl.col("CPR_BARN").is_in(invalid_ids) & ~pl.col("CPR_MOR").is_in(invalid_ids))
    population = population.with_columns(
        pl.col("BIRTHDAY").str.to_datetime(),
        pl.col("GA").str.to_integer(strict=False),
    )
    return population.with_columns(PREGNANCY_START=pl.col("BIRTHDAY") - pl.duration(days=pl.col("GA")))


def load_images(table_cfg, invalid_ids):
    """The imaging table, with STUDY_DATE parsed as in match_images_with_child."""
    columns = list(table_cfg.columns.values())
    images = load_table(table_cfg.table, strict=False, columns=columns).select(columns)
    images = images.rename({v: k for k, v in table_cfg.columns.items()})
    images = images.filter(~pl.col("CPR_MOR").is_in(invalid_ids)).unique()
    return images.with_columns(pl.col("STUDY_DATE").cast(pl.String).str.to_date("%Y%m%d"))


def days_from_pregnancy():
    """Days from the pregnancy to STUDY_DATE: negative before PREGNANCY_START, positive after BIRTHDAY, else 0."""
    study_date = pl.col("STUDY_DATE").cast(pl.Datetime("us"))
    days_before = (study_date - pl.col("PREGNANCY_START")).dt.total_seconds() / 86400
    days_after = (study_date - pl.col("BIRTHDAY")).dt.total_seconds() / 86400
    return (
        pl.when(study_date < pl.col("PREGNANCY_START"))
        .then(days_before)
        .when(study_date > pl.col("BIRTHDAY"))
        .then(days_after)
        .otherwise(0.0)
    )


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

    no_window = population.filter(pl.col("PREGNANCY_START").is_null())
    population = population.filter(pl.col("PREGNANCY_START").is_not_null())
    no_images = population.join(images, on="CPR_MOR", how="anti")

    # Each child with every image of its mother
    pairs = population.join(images, on="CPR_MOR").with_columns(DAYS_FROM_PREGNANCY=days_from_pregnancy())
    in_pregnancy = pairs.filter(pl.col("DAYS_FROM_PREGNANCY") == 0)
    outside = pairs.join(in_pregnancy.select("CPR_BARN").unique(), on="CPR_BARN", how="anti")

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

    logging.info(f"Children in the population: {no_window.height + population.height}")
    logging.info(f"No pregnancy window (GA or BIRTHDAY missing or not parseable): {no_window.height}")
    logging.info(f"Mother has no image: {no_images.height}")
    logging.info(f"Image in pregnancy: {in_pregnancy['CPR_BARN'].n_unique()}")
    logging.info(f"Mother has images, none in pregnancy: {nearest.height}")
    logging.info(f"  nearest image before pregnancy: {nearest.filter(pl.col('NEAREST_DAYS') < 0).height}")
    logging.info(f"  nearest image after birth: {nearest.filter(pl.col('NEAREST_DAYS') > 0).height}")
    logging.info(f"  nearest image in a sibling's pregnancy: {nearest['NEAREST_IN_SIBLING_PREGNANCY'].sum()}")
    logging.info("Days from the pregnancy to the nearest image (negative: before, positive: after birth):")
    log_day_bins(nearest.get_column("NEAREST_DAYS"), list(cfg.nearest_days_breaks))
    nearest.sort("CPR_MOR", "BIRTHDAY").write_csv(cfg.paths.nearest_images_save_path)


if __name__ == "__main__":
    main()
