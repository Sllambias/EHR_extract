import hydra
import logging
import polars as pl
from dotenv import load_dotenv
from EHR_extract.utils.custom_find_functions import match_images_with_child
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


def count_row(source, ids):
    """Unique mothers and children in `ids`. Children are None if `ids` has no CPR_BARN column."""
    children = None
    if "CPR_BARN" in ids.columns:
        children = ids.get_column("CPR_BARN").drop_nulls().n_unique()
    return {"source": source, "mothers": ids.get_column("CPR_MOR").drop_nulls().n_unique(), "children": children}


@hydra.main(
    config_path=get_config_path(),
    config_name="default",
    version_base="1.2",
)
def main(cfg: DictConfig) -> None:
    invalid_ids = list(cfg.invalid_ids)

    sp = load_ids(cfg.SP_tables, ["CPR_MOR", "CPR_BARN"], invalid_ids, strict=cfg.strict)
    sds = load_ids(cfg.SDS_tables, ["CPR_MOR", "CPR_BARN"], invalid_ids, strict=cfg.strict)
    sp_and_sds = pl.concat([sp, sds])
    images = load_ids([cfg.imaging_table], ["CPR_MOR"], invalid_ids, strict=False).unique()
    sp_and_sds_in_images = sp_and_sds.join(images, on="CPR_MOR", how="semi")

    # Children whose mother has an image between BIRTHDAY - GA and BIRTHDAY, as extract.py matches them
    population = merge_population_tables(cfg.population.tables, pl.DataFrame(), strict=cfg.strict)
    population = merge_composed_population_tables(population, cfg.population.population_key, cfg.population.composed_tables)
    population = deduplicate_on_key(population, population_key=cfg.population.deduplication_key)
    population = population.filter(~pl.col("CPR_BARN").is_in(invalid_ids) & ~pl.col("CPR_MOR").is_in(invalid_ids))
    images_in_pregnancy = match_images_with_child(population=population, table_cfg=cfg.imaging_table)

    counts = pl.DataFrame(
        [
            count_row("SP", sp),
            count_row("SDS", sds),
            count_row("SP + SDS", sp_and_sds),
            count_row("Imaging", images),
            count_row("SP + SDS, mother in imaging", sp_and_sds_in_images),
            count_row("SP + SDS, image in pregnancy", images_in_pregnancy),
        ]
    )
    for row in counts.iter_rows(named=True):
        logging.info(f"{row['source']}: {row['mothers']} mothers, {row['children']} children")
    counts.write_csv(cfg.paths.counts_save_path)


if __name__ == "__main__":
    main()
