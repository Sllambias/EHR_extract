import functools
import json
import os
import polars as pl
import re
from EHR_extract.utils.paths import get_config_path
from hydra.core.config_search_path import ConfigSearchPath
from hydra.plugins.search_path_plugin import SearchPathPlugin
import logging

def check_duplicates(table, population_column):
    duplicates = table[population_column].value_counts().filter(pl.col("count") > 1)
    if duplicates.height > 0:
        raise ValueError(
            f"Duplicate entries for key column {population_column}. "
            f"If this comes from an add_column criterion, consider setting date_col to keep the latest value. "
            f"Examples: {duplicates.head(5)}"
        )
    return table


def take_latest_row(table, key_column, date_col):
    table = table.sort([key_column, date_col])
    table = table.group_by(key_column).agg(pl.col("*").last())
    return table


def load_table_path(path, strict=True, n_rows=None, has_header=True, null_values=None, columns=None):
    if strict:
        ignore_errors = False
    else:
        ignore_errors = True

    if path.endswith(".csv"):
        if columns is not None:
            header = pl.scan_csv(path, has_header=has_header).collect_schema().names()
            return pl.read_csv(
                path,
                columns=[c for c in header if c in columns] or None,
                ignore_errors=ignore_errors,
                infer_schema_length=10000000,
                n_rows=n_rows,
                has_header=has_header,
                null_values=null_values,
            )
        try:
            return pl.read_csv(
                path, ignore_errors=ignore_errors, n_rows=n_rows, has_header=has_header, null_values=null_values
            )
        except pl.exceptions.ComputeError:
            return pl.read_csv(
                path,
                ignore_errors=ignore_errors,
                infer_schema_length=10000000,
                n_rows=n_rows,
                has_header=has_header,
                null_values=null_values,
            )
    else:
        raise NotImplementedError(f"Unknown file type for path: {path}. Did you remember to add the file extension?")


def expr_startswith_any(col: pl.Expr, val) -> pl.Expr:
    s = col.cast(pl.String)
    return pl.any_horizontal([s.str.starts_with(p) for p in val])


def column_names(columns):
    """Flatten column names, lists of names and Nones into a set of names."""
    names = set()
    for c in columns:
        if isinstance(c, str):
            names.add(c)
        elif c is not None:
            names |= column_names(c)
    return names


def select_present(table, columns):
    """Select the columns of `table` that are in `columns`, keeping the table's column order."""
    keep = column_names(columns)
    return table.select([c for c in table.columns if c in keep])


def load_table(
    table_cfg,
    strict=True,
    n_rows=None,
    has_header=True,
    null_values=None,
    columns=None,
    _join_depth: int = 0,
):
    """Load a CSV path, or a nested left-join spec of them.

    columns: if given, only these columns and the join keys are read. Names a table lacks are ignored.
    """
    if columns is not None:
        columns = column_names(columns)
    if isinstance(table_cfg, str):
        return load_table_path(
            table_cfg,
            strict=strict,
            n_rows=n_rows,
            has_header=has_header,
            null_values=null_values,
            columns=columns,
        )
    left_on = table_cfg["left_on"]
    right_on = table_cfg["right_on"]
    if columns is not None:
        columns = columns | column_names([left_on, right_on])
    table1 = load_table(
        table_cfg["table1"],
        strict=strict,
        n_rows=n_rows,
        has_header=has_header,
        null_values=null_values,
        columns=columns,
        _join_depth=_join_depth + 1,
    )
    table2 = load_table(
        table_cfg["table2"],
        strict=strict,
        n_rows=n_rows,
        has_header=has_header,
        null_values=null_values,
        columns=columns,
        _join_depth=_join_depth + 1,
    )
    # Use a unique suffix per nested join so `_right` from an inner join
    # does not collide when an outer join also has overlapping columns.
    suffix = f"_join{_join_depth}"
    return table1.join(
        table2,
        left_on=left_on,
        right_on=right_on,
        how="left",
        suffix=suffix,
    )


def to_number(col: pl.Expr) -> pl.Expr:
    """Parse a column as a number; accepts a decimal comma ("7,20") as well as a dot ("7.20")."""
    return col.cast(pl.String).str.strip_chars().str.replace(",", ".", literal=True).cast(pl.Float64, strict=False)


def get_python_operator(operator_str):
    if operator_str == "in":
        return lambda col, val: col.is_in(val)
    elif operator_str == "not_in":
        return lambda col, val: ~col.is_in(val)
    elif operator_str == "startswith":
        return lambda col, val: col.str.starts_with(val)
    elif operator_str == "missing":
        return lambda col, val: col.is_null()
    elif operator_str == "not missing":
        return lambda col, val: col.is_not_null()
    elif operator_str == "==":
        return lambda col, val: col.cast(pl.String) == val
    elif operator_str == "!=":
        return lambda col, val: col.cast(pl.String) != val
    elif operator_str == ">":
        return lambda col, val: to_number(col) > val
    elif operator_str == "<":
        return lambda col, val: to_number(col) < val
    elif operator_str == ">=":
        return lambda col, val: to_number(col) >= val
    elif operator_str == "<=":
        return lambda col, val: to_number(col) <= val
    elif operator_str == "between":
        # Inclusive range: value is [low, high]
        return lambda col, val: to_number(col).is_between(val[0], val[1], closed="both")
    elif operator_str == "not_null":
        return lambda col, val: col.is_not_null()
    elif operator_str == "startswith_any":
        return expr_startswith_any
    elif operator_str == "is_true":
        return lambda col, val: col.cast(pl.Boolean, strict=False) == True
    elif operator_str == "is_false":
        return lambda col, val: col.cast(pl.Boolean, strict=False) == False
    else:
        raise NotImplementedError(f"Unknown operator: {operator_str}")


def filter_numeric_rows(table, column):
    table = table.with_columns(parsed=to_number(pl.col(column)))
    table = table.filter(pl.col("parsed").is_not_null())
    table = table.drop("parsed")
    return table


def update_population(population, key, subset, action):
    pre_discard_population = len(population)
    keys = population.get_column(key).rechunk()
    if action == "exclude":
        discards = subset
        population = population.filter(~keys.is_in(subset))
    elif action == "include":
        # nulls_equal: a null key is reported as discarded unless the subset contains None.
        in_subset = keys.is_in(subset, nulls_equal=True)
        discards = set(keys.filter(~in_subset).unique())
        population = population.filter(in_subset & keys.is_not_null())
    else:
        raise NotImplementedError(f"unexpected action: {action}")
    return population, discards, len(discards), pre_discard_population


def deduplicate_on_key(population, population_key):
    missing_count = pl.sum_horizontal([pl.col(column).is_null().cast(pl.UInt32) for column in population.columns])
    population = population.with_columns(_missing_count=missing_count)
    population = population.sort([population_key, "_missing_count"], descending=[False, False])
    population = population.unique(subset=[population_key], keep="first").drop("_missing_count")
    return population


def merge_population_tables(table_cfgs: list, population, strict=True):
    for table_cfg in table_cfgs:
        tab = load_table(table_cfg.table, strict=strict, columns=list(table_cfg.columns.values()))
        tab = tab.select(list(table_cfg.columns.values()))
        tab = tab.rename({v: k for k, v in table_cfg.columns.items()})
        tab = tab.select(sorted(tab.columns))
        if "GA" in tab.columns:
            tab = filter_numeric_rows(tab, "GA")
        population = population.vstack(tab)
    return population


def dtype_from_cfg(dtype):
    if dtype == "string":
        return pl.String
    elif dtype == "integer":
        return pl.Int64
    elif dtype == "float":
        return pl.Float64
    elif dtype == "boolean":
        return pl.Boolean
    elif dtype == "date":
        return pl.Date
    elif dtype == "datetime":
        return pl.Datetime
    else:
        raise NotImplementedError(f"Unknown dtype: {dtype}")


def convert_to_date(
    name: str,
    date_format: str = "%Y-%m-%d",
    datetime_format: str | None = "%Y-%m-%d %H:%M:%S%.f",
) -> pl.Expr:
    """Force a column to `pl.Date` (optionally accepting datetimes and dropping time)."""
    s = pl.col(name)
    s_str = s.cast(pl.String)
    typed = s.cast(pl.Date, strict=False)
    parsed_date = s_str.str.strptime(pl.Date, date_format, strict=False)
    if datetime_format is None:
        return pl.coalesce([typed, parsed_date])
    parsed_dt_as_date = s_str.str.strptime(pl.Datetime, datetime_format, strict=False).dt.date()
    parsed_iso_dt = s_str.str.strptime(pl.Datetime, "%Y-%m-%dT%H:%M:%S", strict=False).dt.date()
    parsed_iso_dt_frac = s_str.str.strptime(pl.Datetime, "%Y-%m-%dT%H:%M:%S%.f", strict=False).dt.date()
    return pl.coalesce([typed, parsed_date, parsed_dt_as_date, parsed_iso_dt, parsed_iso_dt_frac])


def parse_date(name):
    """Text or date column as a Date. Reads 2019-03-01, 2019-03-01 10:00:00, 20190301 and 01MAR2019."""
    s = pl.col(name).cast(pl.String).str.strip_chars()
    return pl.coalesce(
        s.str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False),
        s.str.to_date("%Y%m%d", strict=False),
        s.str.to_date("%d%b%Y", strict=False),
    )


def convert_to_datetime(
    name: str,
    datetime_format: str = "%Y-%m-%d %H:%M:%S",
) -> pl.Expr:
    """Force a column to `pl.Datetime` using an explicit format."""
    s = pl.col(name)
    s_str = s.cast(pl.String)
    typed = s.cast(pl.Datetime, strict=False)
    parsed_dt = s_str.str.strptime(pl.Datetime, datetime_format, strict=False)
    return pl.coalesce([typed, parsed_dt])


def format_dates(table, columns):
    """Turn date, datetime and date string columns into dates, written as YYYY-MM-DD."""
    for column in columns:
        if table.schema[column] == pl.String:
            table = table.with_columns(pl.col(column).str.to_datetime())
        table = table.with_columns(pl.col(column).cast(pl.Date))
    return table


def date_bound_expr(date_col=None, offset_days=0, subtract_days_col=None) -> pl.Expr | None:
    """Use as date_bound_expr(**cfg.time_conditionals.<window>.min_date): date_col - subtract_days_col + offset_days."""
    if date_col is None:
        return None
    off = int(offset_days) if offset_days is not None else 0
    base = convert_to_date(date_col, date_format="%Y-%m-%d")
    if subtract_days_col is not None:
        days = pl.col(subtract_days_col).cast(pl.Float64, strict=False).cast(pl.Int64)
        base = base - pl.duration(days=days)
    if off == 0:
        return base
    return base + pl.duration(days=off)


def safe_save_df(df: pl.DataFrame, fp) -> pl.DataFrame:
    """Polars CSV writer rejects Object columns; serialize them as JSON strings."""
    exprs = []
    for name in df.columns:
        if df.schema[name] == pl.Object:
            exprs.append(
                pl.col(name)
                .map_elements(
                    lambda x: json.dumps(x, default=str, ensure_ascii=False),
                    return_dtype=pl.String,
                )
                .alias(name)
            )
    df = df.with_columns(exprs) if exprs else df
    df.write_csv(fp)


def merge_composed_population_tables(population, population_merge_on, composed_table_cfgs: list, format_SP_GA=False):
    for composition_cfg in composed_table_cfgs:
        tables = [
            load_table(table_cfg.table, columns=list(table_cfg.columns.values()))
            .select(list(table_cfg.columns.values()))
            .rename({v: k for k, v in table_cfg.columns.items()})
            for table_cfg in composition_cfg.tables
        ]
        merged_table = tables[0]
        for tab in tables[1:]:
            merged_table = merged_table.join(tab, on=composition_cfg.merge_on)
        merged_table = merged_table.select(sorted(merged_table.columns))
        if composition_cfg.format_SP_GA:
            merged_table = merged_table.with_columns(pl.col("GA").map_elements(format_sp_ga, return_dtype=pl.String))
        population = population.vstack(merged_table)

    return population


def format_sp_ga(ga_str):
    # Assuming GA is in the format "XX weeks YY days"
    if isinstance(ga_str, str):
        parts = ga_str.split()
        if len(parts) == 0 or not parts[0].isnumeric():
            return None
        if len(parts) == 1:
            return str(int(parts[0]) * 7)
        weeks = int(parts[0])
        days = int(parts[1][0])
        return str(weeks * 7 + days)
    else:
        return None


def format_criterion(criterion):
    def get_standard_format(condition):
        return f"{condition.get('standard', None)} {condition.get('column', None)} {condition.get('operator', None)} {condition.get('value', None)}"

    def get_custom_format(condition):
        return f"{condition.get('custom', None)} {condition.get('function', None)} {condition['args'].get('operator', None)} {condition['args'].get('value', None)}"

    crit_str = f"{criterion.action} IF: "
    s = [get_standard_format(cond) if "standard" in cond else get_custom_format(cond) for cond in criterion.conditions]
    output = crit_str + " ".join(s)
    return output


class RecursiveSearchpathPlugin(SearchPathPlugin):
    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        for root, dirs, files in os.walk(get_config_path()):
            for path in dirs:
                search_path.append(provider="recursive-searchpath-plugin", path="file://" + os.path.join(root, path))


def get_physical_deltas_post_PN_processing(
    image,
    physical_delta_x,
    physical_delta_y,
    region_location_min_x0,
    region_location_max_x1,
    region_location_min_y0,
    region_location_max_y1,
):
    x, y = image.size
    assert x == region_location_max_x1, f"{x} != {region_location_max_x1}"

    resampled_x = 224
    resampled_y = 224

    resampling_ratio_x = x / resampled_x
    resampled_physical_delta_x = physical_delta_x * resampling_ratio_x

    y_crop = abs(region_location_min_y0 - region_location_max_y1)
    y_cropped = y - y_crop

    resampling_ratio_y = y_cropped / resampled_y
    resampled_physical_delta_y = physical_delta_y * resampling_ratio_y

    return resampled_physical_delta_x, resampled_physical_delta_y


def calculate_region_y_ratio(image, region_location_max_y1):
    _, y = image.size
    return region_location_max_y1 / y


def downsample_segmentation_and_insert_black_bar(segmentation, y_downsample_ratio):
    x, y = segmentation.size
    canvas = torch.zeros((3, x, y))

    y_downsampled = int(y * (1 - y_downsample_ratio))

    tf = torchvision.transforms.Compose(
        [
            torchvision.transforms.PILToTensor(),
            torchvision.transforms.Resize(
                (x, y_downsampled), interpolation=torchvision.transforms.InterpolationMode.NEAREST_EXACT
            ),
        ]
    )

    resampled_seg = tf(segmentation)
    canvas[:, :, y - y_downsampled :] = resampled_seg
    return canvas


if __name__ == "__main__":
    import argparse
    import os
    import torch
    import torchvision
    from PIL import Image

    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="/Users/zcr545/Desktop/Projects/repos/EHR_extract/test_data/all_images_X.csv")
    args = parser.parse_args()

    for idx, row in enumerate(pl.read_csv(args.path).iter_rows(named=True)):
        if idx > 10:
            break
        if not os.path.isfile(row["no_ocr_preprocessed_file_path"]):
            continue

        try:
            image = Image.open(row["no_ocr_preprocessed_file_path"])
            resampled_physical_delta_x, resampled_physical_delta_y = get_physical_deltas_post_PN_processing(
                image=image,
                physical_delta_x=float(row["physical_delta_y"]),
                physical_delta_y=float(row["physical_delta_y"]),
                region_location_min_x0=int(row["region_location_min_x0"]),
                region_location_max_x1=int(row["region_location_max_x1"]),
                region_location_min_y0=int(row["region_location_min_y0"]),
                region_location_max_y1=int(row["region_location_max_y1"]),
            )
            top_bar_ratio = calculate_region_y_ratio(image=image, region_location_max_y1=int(row["region_location_max_y1"]))
            x = downsample_segmentation_and_insert_black_bar(image, top_bar_ratio)
        except ValueError as e:  # Will skip when deltas or reg locs are lists
            print(f"skipping case. Due to error: {e}")

        print(resampled_physical_delta_x, resampled_physical_delta_y)


def make_shared_keys_unique(population, key, mother_key, id_from, min_mothers=10, prefix="SB"):
    """Some registers give one placeholder ID to many children (e.g. stillbirths in mfr before 2019).
    A real child ID never has more than one mother, so a key value seen with at least `min_mothers`
    different mothers is a placeholder. Its rows get a synthetic ID: prefix + the `id_from` values."""
    groups = (
        population.filter(pl.col(key).is_not_null() & pl.col(mother_key).is_not_null())
        .group_by(key)
        .agg(pl.col(mother_key).n_unique().alias("_n_mothers"))
    )
    shared = groups.filter(pl.col("_n_mothers") >= min_mothers)
    if shared.height == 0:
        logging.info(f"make_shared_keys_unique: no {key} value with >= {min_mothers} mothers")
        return population
    is_shared = pl.col(key).is_in(shared[key].implode())
    n_rows = population.filter(is_shared).height
    new_id = pl.concat_str(
        [pl.lit(prefix)] + [pl.col(c).cast(pl.Utf8).str.slice(0, 10) for c in id_from], separator="_"
    )
    population = population.with_columns(pl.when(is_shared).then(new_id).otherwise(pl.col(key)).alias(key))
    logging.info(
        f"make_shared_keys_unique: {shared.height} placeholder {key} value(s) "
        f"(mothers per value: {shared['_n_mothers'].to_list()}); {n_rows} rows got a synthetic ID ({prefix}_...)"
    )
    return population
