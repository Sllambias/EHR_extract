import polars as pl
from EHR_extract.utils.utils import (
    deduplicate_on_key,
    load_table,
    merge_composed_population_tables,
    merge_population_tables,
)


def load_ids(table_cfgs, keys, invalid_ids, strict=True):
    """The `keys` columns of the tables, stacked as strings, with invalid IDs set to null."""
    tables = []
    for table_cfg in table_cfgs:
        columns = [table_cfg.columns[key] for key in keys]
        table = load_table(table_cfg.table, strict=strict, columns=columns).select(columns)
        table = table.rename({table_cfg.columns[key]: key for key in keys})
        tables.append(table.cast(pl.String))
    ids = pl.concat(tables)
    for key in keys:
        ids = ids.with_columns(pl.when(pl.col(key).is_in(invalid_ids)).then(None).otherwise(pl.col(key)).alias(key))
    return ids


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
        pl.when(pl.col("PREGNANCY_START").is_null())
        .then(None)
        .when(study_date < pl.col("PREGNANCY_START"))
        .then(days_before)
        .when(study_date > pl.col("BIRTHDAY"))
        .then(days_after)
        .otherwise(0.0)
    )


def pair_with_images(population, images):
    """Each child with a pregnancy window, joined with every image of its mother."""
    population = population.filter(pl.col("PREGNANCY_START").is_not_null())
    return population.join(images, on="CPR_MOR").with_columns(DAYS_FROM_PREGNANCY=days_from_pregnancy())


def add_image_category(population, images, pairs):
    """Add IMAGE_CATEGORY: whether the child has an image in pregnancy, or why not."""
    mothers_with_images = images.select("CPR_MOR").unique().with_columns(MOTHER_HAS_IMAGE=pl.lit(True))
    children_with_images = pairs.filter(pl.col("DAYS_FROM_PREGNANCY") == 0).select("CPR_BARN").unique()
    children_with_images = children_with_images.with_columns(IMAGE_IN_PREGNANCY=pl.lit(True))
    population = population.join(mothers_with_images, on="CPR_MOR", how="left")
    population = population.join(children_with_images, on="CPR_BARN", how="left")
    category = (
        pl.when(pl.col("PREGNANCY_START").is_null())
        .then(pl.lit("no pregnancy window"))
        .when(pl.col("MOTHER_HAS_IMAGE").is_null())
        .then(pl.lit("mother has no image"))
        .when(pl.col("IMAGE_IN_PREGNANCY").is_null())
        .then(pl.lit("images only outside pregnancy"))
        .otherwise(pl.lit("image in pregnancy"))
    )
    return population.with_columns(IMAGE_CATEGORY=category).drop("MOTHER_HAS_IMAGE", "IMAGE_IN_PREGNANCY")


def summarize_image_categories(children, by):
    """For each value of the `by` columns: children, children without an image in pregnancy, and why."""
    category = pl.col("IMAGE_CATEGORY")
    summary = children.group_by(by).agg(
        children=pl.len(),
        missing=(category != "image in pregnancy").sum(),
        no_pregnancy_window=(category == "no pregnancy window").sum(),
        mother_has_no_image=(category == "mother has no image").sum(),
        images_only_outside_pregnancy=(category == "images only outside pregnancy").sum(),
    )
    summary = summary.with_columns(percent_missing=(100 * pl.col("missing") / pl.col("children")).round(1))
    return summary.sort(by, nulls_last=True)
