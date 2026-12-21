import hydra
import logging
import polars as pl
from dotenv import load_dotenv
from EHR_extract.extract import extract_from_cfg
from EHR_extract.utils.image_coverage import (
    add_image_category,
    load_images,
    load_population,
    pair_with_images,
    summarize_image_categories,
)
from EHR_extract.utils.paths import get_config_path
from EHR_extract.utils.utils import RecursiveSearchpathPlugin, load_table
from hydra.core.plugins import Plugins
from omegaconf import DictConfig, OmegaConf

load_dotenv()
Plugins.instance().register(RecursiveSearchpathPlugin)


def hospital_code(column):
    """SHAK hospital codes as 4-character strings, e.g. 516 -> "0516"."""
    return column.cast(pl.String).str.zfill(4)


def load_region_lookup(table_cfg):
    """The most common region and hospital name of each SHAK hospital code."""
    columns = list(table_cfg.columns.values())
    table = load_table(table_cfg.table, columns=columns).select(columns)
    table = table.rename({v: k for k, v in table_cfg.columns.items()})
    table = table.with_columns(hospital_code(pl.col("HOSPITAL_CODE"))).drop_nulls("HOSPITAL_CODE")
    return table.group_by("HOSPITAL_CODE").agg(
        REGION_SHAK=pl.col("REGION").drop_nulls().mode().sort().first(),
        HOSPITAL_SHAK=pl.col("HOSPITAL").drop_nulls().mode().sort().first(),
    )


def add_region(children, region_lookup):
    """Add REGION, the source it came from, and HOSPITAL."""
    children = children.with_columns(hospital_code(pl.col("HOSPITAL_CODE")))
    children = children.join(region_lookup, on="HOSPITAL_CODE", how="left")
    region_source = (
        pl.when(pl.col("REGION_SHAK").is_not_null())
        .then(pl.lit("SHAK code"))
        .when(pl.col("REGION_NYFOEDTE").is_not_null())
        .then(pl.lit("nyfoedte"))
        .when(pl.col("REGION_SP").is_not_null())
        .then(pl.lit("SP, mother's region"))
    )
    # "Region Hovedstaden" and "Hovedstaden" are the same region
    region = pl.coalesce("REGION_SHAK", "REGION_NYFOEDTE", "REGION_SP").str.strip_prefix("Region ")
    return children.with_columns(
        REGION=region.fill_null("unknown"),
        REGION_SOURCE=region_source,
        HOSPITAL=pl.coalesce("HOSPITAL_SHAK", "HOSPITAL_NYFOEDTE", "HOSPITAL_SP", "HOSPITAL_CODE"),
    )


@hydra.main(
    config_path=get_config_path(),
    config_name="default",
    version_base="1.2",
)
def main(cfg: DictConfig) -> None:
    invalid_ids = list(cfg.invalid_ids)
    population = load_population(cfg.population, invalid_ids, strict=cfg.strict)
    images = load_images(cfg.imaging_table, invalid_ids)
    population = add_image_category(population, images, pair_with_images(population, images))

    # Only the add_column criteria: given imaging_table, extract_from_cfg would also match images
    OmegaConf.resolve(cfg)
    criteria_cfg = OmegaConf.masked_copy(cfg, ["population", "strict", "conditional_criteria"])
    population, _ = extract_from_cfg(criteria_cfg, population)
    children = add_region(population, load_region_lookup(cfg.region_lookup))
    children = children.with_columns(BIRTH_YEAR=pl.col("BIRTHDAY").dt.year())

    by_region = summarize_image_categories(children, ["REGION"])
    by_year = summarize_image_categories(children, ["BIRTH_YEAR"])
    by_region_year = summarize_image_categories(children, ["REGION", "BIRTH_YEAR"])
    region_sources = children.group_by("REGION_SOURCE").len().sort("len", descending=True)
    unmapped_codes = children.filter(pl.col("HOSPITAL_CODE").is_not_null() & pl.col("REGION_SHAK").is_null())
    unmapped_codes = unmapped_codes.group_by("HOSPITAL_CODE").len().sort("len", descending=True).head(20)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, fmt_str_lengths=40, tbl_hide_dataframe_shape=True):
        logging.info(f"Where REGION comes from:\n{region_sources}")
        logging.info(f"Most common hospital codes without a region in the lookup:\n{unmapped_codes}")
        logging.info(f"By region:\n{by_region}")
        logging.info(f"By birth year:\n{by_year}")

    children = children.select(
        "CPR_BARN",
        "CPR_MOR",
        "BIRTHDAY",
        "BIRTH_YEAR",
        "GA",
        "IMAGE_CATEGORY",
        "REGION",
        "REGION_SOURCE",
        "HOSPITAL",
        "HOSPITAL_CODE",
        "REGION_NYFOEDTE",
        "REGION_SP",
    )
    children.sort("CPR_MOR", "BIRTHDAY").write_csv(cfg.paths.children_save_path)
    by_region.write_csv(cfg.paths.by_region_save_path)
    by_year.write_csv(cfg.paths.by_year_save_path)
    by_region_year.write_csv(cfg.paths.by_region_year_save_path)


if __name__ == "__main__":
    main()
