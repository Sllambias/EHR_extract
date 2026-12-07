import hydra
import logging
import polars as pl
from dotenv import load_dotenv
from EHR_extract.utils.image_coverage import load_ids, load_population, pair_with_images
from EHR_extract.utils.paths import get_config_path
from EHR_extract.utils.utils import RecursiveSearchpathPlugin, load_table
from hydra.core.plugins import Plugins
from omegaconf import DictConfig

load_dotenv()
Plugins.instance().register(RecursiveSearchpathPlugin)


def load_scan_days(table_cfg, invalid_ids):
    """Number of images per mother and study date. Invalid mother IDs and unparseable dates become null."""
    mother_column = table_cfg.columns.CPR_MOR
    date_column = table_cfg.columns.STUDY_DATE
    images = load_table(table_cfg.table, strict=False, columns=[mother_column, date_column]).select(mother_column, date_column)
    images = images.rename({mother_column: "CPR_MOR", date_column: "STUDY_DATE"})
    images = images.with_columns(
        pl.when(pl.col("CPR_MOR").is_in(invalid_ids)).then(None).otherwise(pl.col("CPR_MOR")).cast(pl.String).alias("CPR_MOR"),
        pl.col("STUDY_DATE").cast(pl.String).str.to_date("%Y%m%d", strict=False),
    )
    return images.group_by("CPR_MOR", "STUDY_DATE").agg(N_IMAGES=pl.len())


def position_in_pregnancies(pairs):
    """Per mother and study date: in a pregnancy or not, births before it, pregnancies after it, days to the nearest."""
    days = pl.col("DAYS_FROM_PREGNANCY")
    return pairs.group_by("CPR_MOR", "STUDY_DATE").agg(
        IN_PREGNANCY=(days == 0).any(),
        BIRTHS_BEFORE=(days > 0).sum(),
        PREGNANCIES_AFTER=(days < 0).sum(),
        NEAREST_DAYS=days.sort_by(days.abs()).first(),
    )


def image_category():
    """Whether the scan day is in one of the mother's pregnancies, or why not."""
    return (
        pl.when(pl.col("CPR_MOR").is_null())
        .then(pl.lit("no mother ID"))
        .when(pl.col("STUDY_DATE").is_null())
        .then(pl.lit("no study date"))
        .when(pl.col("MOTHER_IN_SP_SDS").is_null())
        .then(pl.lit("mother not in SP/SDS"))
        .when(pl.col("MOTHER_IN_POPULATION").is_null())
        .then(pl.lit("her births not in the population"))
        .when(pl.col("IN_PREGNANCY").is_null())
        .then(pl.lit("no pregnancy window for her births"))
        .when(pl.col("IN_PREGNANCY"))
        .then(pl.lit("in a pregnancy"))
        .when(pl.col("BIRTHS_BEFORE") == 0)
        .then(pl.lit("before her first pregnancy"))
        .when(pl.col("PREGNANCIES_AFTER") == 0)
        .then(pl.lit("after her last birth"))
        .otherwise(pl.lit("between pregnancies"))
    )


def summarize(scan_days, by):
    """Images, scan days and mothers for each value of the `by` columns."""
    summary = scan_days.group_by(by).agg(
        images=pl.col("N_IMAGES").sum(),
        scan_days=pl.len(),
        mothers=pl.col("CPR_MOR").drop_nulls().n_unique(),
    )
    return summary.sort(by, nulls_last=True)


@hydra.main(
    config_path=get_config_path(),
    config_name="default",
    version_base="1.2",
)
def main(cfg: DictConfig) -> None:
    invalid_ids = list(cfg.invalid_ids)
    scan_days = load_scan_days(cfg.imaging_table, invalid_ids)
    sp_sds_tables = list(cfg.SP_tables) + list(cfg.SDS_tables)
    mothers = load_ids(sp_sds_tables, ["CPR_MOR"], invalid_ids, strict=cfg.strict).drop_nulls().unique()
    mothers = mothers.with_columns(MOTHER_IN_SP_SDS=pl.lit(True))
    population = load_population(cfg.population, invalid_ids, strict=cfg.strict)
    population_mothers = population.select("CPR_MOR").unique().with_columns(MOTHER_IN_POPULATION=pl.lit(True))
    pairs = pair_with_images(population, scan_days.drop_nulls(["CPR_MOR", "STUDY_DATE"]))

    scan_days = scan_days.join(mothers, on="CPR_MOR", how="left")
    scan_days = scan_days.join(population_mothers, on="CPR_MOR", how="left")
    scan_days = scan_days.join(position_in_pregnancies(pairs), on=["CPR_MOR", "STUDY_DATE"], how="left")
    scan_days = scan_days.with_columns(IMAGE_CATEGORY=image_category(), STUDY_YEAR=pl.col("STUDY_DATE").dt.year())

    categories = summarize(scan_days, ["IMAGE_CATEGORY"]).sort("images", descending=True)
    categories = categories.with_columns(percent_images=(100 * pl.col("images") / pl.col("images").sum()).round(2))
    by_year = summarize(scan_days, ["STUDY_YEAR", "IMAGE_CATEGORY"])
    # Mothers with pregnancies, scanned outside all of them
    outside = scan_days.filter(pl.col("IN_PREGNANCY").not_())
    bins = pl.col("NEAREST_DAYS").cut(list(cfg.nearest_days_breaks), include_breaks=True)
    outside = outside.with_columns(
        DAYS_BREAKPOINT=bins.struct.field("breakpoint"),
        DAYS_BIN=bins.struct.field("category").cast(pl.String),
    )
    by_days = summarize(outside, ["IMAGE_CATEGORY", "DAYS_BREAKPOINT", "DAYS_BIN"])

    images_by_year = by_year.pivot(on="IMAGE_CATEGORY", index="STUDY_YEAR", values="images", sort_columns=True)
    images_by_days = by_days.pivot(on="IMAGE_CATEGORY", index=["DAYS_BREAKPOINT", "DAYS_BIN"], values="images")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=300, fmt_str_lengths=40, tbl_hide_dataframe_shape=True):
        logging.info(f"Images: {scan_days['N_IMAGES'].sum()} on {scan_days.height} scan days (mother and study date)")
        logging.info(f"Images per category:\n{categories}")
        logging.info(f"Images per study year:\n{images_by_year.fill_null(0).sort('STUDY_YEAR', nulls_last=True)}")
        logging.info(
            "Images outside the mother's pregnancies, by days to the nearest one "
            f"(negative: before it starts, positive: after the birth):\n{images_by_days.fill_null(0).sort('DAYS_BREAKPOINT')}"
        )

    categories.write_csv(cfg.paths.categories_save_path)
    by_year.write_csv(cfg.paths.by_year_save_path)
    by_days.write_csv(cfg.paths.by_days_save_path)
    unlinked = scan_days.filter(pl.col("IMAGE_CATEGORY") != "in a pregnancy").select(
        "CPR_MOR",
        "STUDY_DATE",
        "N_IMAGES",
        "IMAGE_CATEGORY",
        "NEAREST_DAYS",
        "BIRTHS_BEFORE",
        "PREGNANCIES_AFTER",
    )
    unlinked.sort("CPR_MOR", "STUDY_DATE", nulls_last=True).write_csv(cfg.paths.unlinked_scan_days_save_path)


if __name__ == "__main__":
    main()
