import logging
import polars as pl
from EHR_extract.utils.utils import (
    check_duplicates,
    convert_to_date,
    date_bound_expr,
    dtype_from_cfg,
    filter_numeric_rows,
    get_python_operator,
    load_table,
    parse_date,
    select_present,
    take_latest_row,
)
from omegaconf import ListConfig


def match_value_on_birthdate(
    population, value_time_column, population_birthdate_column, population_gestational_age_column, include_days_after_birth=0
):
    population = filter_numeric_rows(population, population_gestational_age_column)
    population = population.with_columns(
        conception_date=pl.col(population_birthdate_column).str.to_datetime()
        - pl.duration(days=pl.col(population_gestational_age_column).cast(pl.Int64))
    )
    population = population.filter(
        (pl.col(value_time_column).str.to_datetime() >= pl.col("conception_date"))
        & (
            pl.col(value_time_column).str.to_datetime()
            <= pl.col(population_birthdate_column).str.to_datetime().dt.offset_by(f"{include_days_after_birth}d")
        )
    )
    return population


def match_value_with_child_cpr_on_lpr_id_to_mom_cpr_to_birthdate(
    operator,
    value,
    value_table_path,
    value_column,
    value_time_column,
    value_id_column,
    mapping_table_path,
    mapping_table_id_column,
    mapping_table_mom_cpr_column,
    population,
    population_mom_cpr_column,
    population_child_cpr_column,
    population_birth_column,
    population_gestational_age_column,
    population_key_column,
    include_days_after_birth=0,
):
    """
    This function takes tables A, B and C and matches a Value in Table A with a child CPR in Table C by:
    Finding the values, LPR_ID and value_timestamps in Table A
    Then matching the LPR_ID to the mom_CPR in Table B
    Then matching the mom_CPR to child_CPR in Table C
    and finally filtering the child_CPR if the value_timestamps fall within their pregnancy
    """
    # Includes population's columns: same-named columns in these tables take precedence in the joins.
    columns = [
        value_column,
        value_time_column,
        value_id_column,
        mapping_table_id_column,
        mapping_table_mom_cpr_column,
        population_mom_cpr_column,
        population_child_cpr_column,
        population_birth_column,
        population_gestational_age_column,
        population_key_column,
    ]
    value_table = load_table(value_table_path, columns=columns)
    py_operator = get_python_operator(operator[0])
    value_table = value_table.with_columns(positive=py_operator(pl.col(value_column), value))

    mapping_table = load_table(mapping_table_path, columns=columns)
    joined = value_table.join(
        mapping_table,
        left_on=value_id_column,
        right_on=mapping_table_id_column,
        how="inner",
    )
    joined = joined.join(
        population,
        left_on=mapping_table_mom_cpr_column,
        right_on=population_mom_cpr_column,
        how="inner",
    )

    joined = match_value_on_birthdate(
        population=joined,
        value_time_column=value_time_column,
        population_birthdate_column=population_birth_column,
        population_gestational_age_column=population_gestational_age_column,
        include_days_after_birth=include_days_after_birth,
    )

    # Get the unique child CPRs
    if operator[1] == "any":
        joined = joined.filter(pl.col("positive").any().over(population_child_cpr_column))
    elif operator[1] == "all":
        joined = joined.filter(pl.col("positive").all().over(population_child_cpr_column))
    population = population.filter(pl.col(population_key_column).rechunk().is_in(set(joined[population_child_cpr_column])))
    matches = set(population[population_child_cpr_column].unique())
    return matches


def match_value_with_child_cpr_on_birth_id(
    operator,
    value,
    value_table_path,
    value_column,
    value_table_birth_id_column,
    mapping_table_path,
    mapping_table_birth_id_column,
    mapping_table_child_cpr_column,
    population,
    population_key_column,
):
    # Includes population's columns: same-named columns in these tables take precedence in the joins.
    columns = [
        value_column,
        value_table_birth_id_column,
        mapping_table_birth_id_column,
        mapping_table_child_cpr_column,
        population_key_column,
    ]
    value_table = load_table(value_table_path, columns=columns)

    py_operator = get_python_operator(operator[0])
    value_table = value_table.with_columns(positive=py_operator(pl.col(value_column), value))

    mapping_table = load_table(mapping_table_path, columns=columns)
    mapping_table = mapping_table.filter(
        pl.col(mapping_table_child_cpr_column).rechunk().is_in(set(population[population_key_column]))
    )

    joined = value_table.join(
        mapping_table,
        left_on=value_table_birth_id_column,
        right_on=mapping_table_birth_id_column,
        how="inner",
    )
    joined = joined.join(population, left_on=mapping_table_child_cpr_column, right_on=population_key_column, how="inner")

    # Get the unique child CPRs
    if operator[1] == "any":
        joined = joined.filter(pl.col("positive").any().over(mapping_table_child_cpr_column))
    elif operator[1] == "all":
        joined = joined.filter(pl.col("positive").all().over(mapping_table_child_cpr_column))
    population = population.filter(pl.col(population_key_column).rechunk().is_in(set(joined[mapping_table_child_cpr_column])))
    matches = set(population[population_key_column].unique())

    return matches


def match_value_with_child_cpr_on_birthdate(
    operator,
    value,
    value_table_path,
    value_column,
    value_time_column,
    value_mother_cpr_column,
    population,
    population_mother_cpr_column,
    population_child_cpr_column,
    population_birth_column,
    population_gestational_age_column,
    population_key_column,
    include_days_after_birth=0,
):
    # Includes population's columns: same-named columns in this table take precedence in the join.
    columns = [
        value_column,
        value_time_column,
        value_mother_cpr_column,
        population_mother_cpr_column,
        population_child_cpr_column,
        population_birth_column,
        population_gestational_age_column,
        population_key_column,
    ]
    value_table = load_table(value_table_path, columns=columns)

    # Filter based on operator and value
    py_operator = get_python_operator(operator[0])
    value_table = value_table.with_columns(positive=py_operator(pl.col(value_column), value))

    # Join on mother's CPR
    joined = value_table.join(population, left_on=value_mother_cpr_column, right_on=population_mother_cpr_column, how="inner")

    joined = match_value_on_birthdate(
        population=joined,
        value_time_column=value_time_column,
        population_birthdate_column=population_birth_column,
        population_gestational_age_column=population_gestational_age_column,
        include_days_after_birth=include_days_after_birth,
    )

    # Get the unique child CPRs
    if operator[1] == "any":
        joined = joined.filter(pl.col("positive").any().over(population_child_cpr_column))
    elif operator[1] == "all":
        joined = joined.filter(pl.col("positive").all().over(population_child_cpr_column))

    population = population.filter(
        pl.col(population_child_cpr_column).rechunk().is_in(set(joined[population_child_cpr_column]))
    )
    matches = set(population[population_child_cpr_column].unique())

    return matches


def match_years_with_child_cpr_on_birthdate(
    date_start,
    date_end,
    value_table_path,
    value_time_column,
    value_child_cpr_column,
    population,
    population_key_column,
):
    value_table = load_table(value_table_path, columns=[value_time_column, value_child_cpr_column, population_key_column])

    start = pl.lit(date_start).str.to_date("%d%m%Y")
    end = pl.lit(date_end).str.to_date("%d%m%Y")
    value_table = value_table.filter(pl.col(value_time_column).str.to_datetime(strict=False).dt.date().is_between(start, end))

    joined = population.join(value_table, left_on=population_key_column, right_on=value_child_cpr_column, how="inner")
    matches = set(joined[population_key_column].unique())
    return matches


def match_images_with_child(
    population, table_cfg, study_date_key="STUDY_DATE", mom_key="CPR_MOR", birthday_key="BIRTHDAY", ga_key="GA"
):
    """
    Barn CPR periode fra  fødselsdato - GA i dage til fødselsdato og så er alle billeder fra mor i den periode tilskrevet
    barns CPR. Så kan tvillinger også få tildelt samme billeder.
    """
    table = load_table(table_cfg.table, strict=False, columns=list(table_cfg.columns.values()))
    table = table.select(list(table_cfg.columns.values()))
    table = table.rename({v: k for k, v in table_cfg.columns.items()})
    table = table.join(population, left_on=mom_key, right_on=mom_key)
    table = table.with_columns(pl.col(birthday_key).cast(pl.String).str.to_datetime())
    n_rows = len(table)
    table = table.filter(pl.col(study_date_key).cast(pl.String).str.strip_chars().fill_null("") != "")
    logging.info(f"Images without a study date removed: {n_rows - len(table)}")
    table = table.with_columns(pl.col(study_date_key).cast(pl.String).str.to_date("%Y%m%d"))
    table = table.with_columns(pl.col(ga_key).cast(pl.Float64, strict=False).cast(pl.Int64))
    table = table.unique()
    table = table.with_columns(
        image_during_pregnancy=pl.col(study_date_key).is_between(
            pl.col(birthday_key) - pl.duration(days=pl.col(ga_key)), pl.col(birthday_key)
        )
    )
    logging.info(
        f"Valid images: {len(table)} with moms: {len(table[mom_key].unique())} before filtering for image_during_pregnancy  \n"
    )
    table = table.filter(pl.col("image_during_pregnancy"))
    logging.info(
        f"Valid images: {len(table)} with moms: {len(table[mom_key].unique())} after matching image + EHR matching.  \n"
    )
    return table


def merge_population_on(population, table, merge_key, population_key_column):
    logging.info(f"Merging population of size {len(population)} with {table}")
    table = load_table(table)
    logging.info(logging.info(f"Merging population with table of size {len(table)}"))
    population = population.join(table, left_on=population_key_column, right_on=merge_key)
    logging.info(f"Population size after merge: {len(population)}")
    return population


def find_images_within_time_windows(
    scan_date_column,
    image_path_column,
    min_diff_days_scan_to_delivery,
    max_diff_days_scan_to_delivery,
    min_ga_in_days_at_scan,
    max_ga_in_days_at_scan,
    population,
    population_key_column,
    population_delivery_date_column="BIRTHDAY",
    population_ga_in_days_at_delivery_column="GA",
    add_columns=False,
):
    """Keep images inside both windows. add_columns keeps the columns scan_to_delivery and ga_at_scan (days)."""
    discard_stats = {"n_population_before_discard": len(population)}
    # Calculate absolute difference in days
    population = population.with_columns(
        scan_to_delivery=((pl.col(population_delivery_date_column) - pl.col(scan_date_column)).dt.total_days())
    )

    population = population.filter(
        (min_diff_days_scan_to_delivery < pl.col("scan_to_delivery"))
        & (pl.col("scan_to_delivery") < max_diff_days_scan_to_delivery)
    )

    population = filter_numeric_rows(population, population_ga_in_days_at_delivery_column)
    population = population.with_columns(
        ga_at_scan=(pl.col(population_ga_in_days_at_delivery_column)).cast(pl.Float64) - pl.col("scan_to_delivery")
    )
    population = population.filter(
        (min_ga_in_days_at_scan < pl.col("ga_at_scan")) & (pl.col("ga_at_scan") < max_ga_in_days_at_scan)
    )
    if add_columns:
        population = population.with_columns(pl.col("ga_at_scan").cast(pl.Int64))
    else:
        population = population.drop(["ga_at_scan", "scan_to_delivery"])
    discard_stats.update(
        {
            "criteria": "find_images_and_timedeltas",
            "discards": "N/A",
            "n_discards": discard_stats["n_population_before_discard"] - len(population),
        }
    )
    return population, discard_stats


def find_images_with_one_region(columns, population, population_key_column):
    """Drop images where any of the columns holds a list of values, such as "[0.01, 0.02]" for flow images."""
    discard_stats = {"n_population_before_discard": len(population)}
    for column in columns:
        n_values = pl.col(column).cast(pl.String).str.strip_chars("[] ").str.split(",").list.len()
        population = population.filter(n_values.fill_null(1) == 1)

    discard_stats.update(
        {
            "criteria": "find_images_with_one_region",
            "discards": "N/A",
            "n_discards": discard_stats["n_population_before_discard"] - len(population),
        }
    )
    return population, discard_stats


def find_images_with_predicted_classes(
    table,
    image_path_column,
    population,
    population_image_path_column,
    population_key_column,
    classes=None,
    class_column=None,
    confidence_column=None,
    confidence_threshold=None,
):
    """Keep images whose class_column is in classes and whose confidence_column is above confidence_threshold, if given."""
    discard_stats = {"n_population_before_discard": len(population)}

    table_path = table
    table = load_table(table, columns=[image_path_column, class_column, confidence_column])
    logging.debug(f"Table rows total: {len(table)} for table: {table_path}")

    if class_column is not None:
        table = table.filter(pl.col(class_column).is_in(classes))
        logging.debug(f"Table rows matching predicted classes: {len(table)}")

    if confidence_column is not None:
        if confidence_threshold is None:
            raise ValueError("confidence_column needs confidence_threshold")
        table = table.filter(pl.col(confidence_column).cast(pl.Float64, strict=False) > confidence_threshold)
        logging.debug(f"Table rows with {confidence_column} above {confidence_threshold}: {len(table)}")

    matched_paths = table[image_path_column]

    population = population.filter(pl.col(population_image_path_column).rechunk().is_in(matched_paths.implode()))
    logging.debug(f"Table rows matching population: {len(population)}")

    discard_stats.update(
        {
            "criteria": "find_images_with_predicted_classes",
            "discards": "N/A",
            "n_discards": discard_stats["n_population_before_discard"] - len(population),
        }
    )
    return population, discard_stats


def find_event_dates(
    population,
    population_key_column,
    table,
    match_on,
    population_column,
    code_column,
    operator,
    codes,
    date_column=None,
    date_is_placement=True,
    time_window=None,
):
    """Events of the population's children in table, with their date and whether it is a placement date."""
    assert operator in ["in", "startswith_any"], f"{table}: operator must be in or startswith_any"
    assert isinstance(codes, (list, ListConfig)), f"{table}: codes must be a list"
    assert time_window is not None or population_column == population_key_column, (
        f"{table}: matching on {population_column} needs a time_window"
    )
    events = load_table(table, columns=[match_on, code_column, date_column])
    events = events.filter(get_python_operator(operator)(pl.col(code_column), list(codes)))
    children = population.unique(population_key_column)
    events = events.join(children, left_on=match_on, right_on=population_column, coalesce=False)
    if date_column is None:
        events = events.with_columns(EVENT_DATE=pl.lit(None, pl.Date))
    else:
        events = events.with_columns(EVENT_DATE=parse_date(date_column))
    if time_window is not None:
        min_date = date_bound_expr(**time_window["min_date"])
        max_date = date_bound_expr(**time_window["max_date"])
        events = events.filter(pl.col("EVENT_DATE").is_null() | pl.col("EVENT_DATE").is_between(min_date, max_date))
    is_placement = date_is_placement and date_column is not None
    return events.select(population_key_column, "EVENT_DATE", IS_PLACEMENT=pl.lit(is_placement))


def find_images_before_event(sources, population, population_key_column, keep_same_day=False, study_date_column="STUDY_DATE"):
    """Keep images taken before the child's earliest placement event. Children with only undated events lose all images."""
    discard_stats = {"n_population_before_discard": len(population)}
    events = pl.concat([find_event_dates(population, population_key_column, **source) for source in sources])
    first_events = events.group_by(population_key_column).agg(
        FIRST_EVENT=pl.col("EVENT_DATE").filter(pl.col("IS_PLACEMENT")).min()
    )
    population = population.join(first_events, on=population_key_column, how="left")
    if keep_same_day:
        before_event = pl.col(study_date_column) <= pl.col("FIRST_EVENT")
    else:
        before_event = pl.col(study_date_column) < pl.col("FIRST_EVENT")
    no_event = ~pl.col(population_key_column).is_in(first_events[population_key_column].implode())
    population = population.filter(no_event | before_event.fill_null(False)).drop("FIRST_EVENT")
    discard_stats.update(
        {
            "criteria": "find_images_before_event",
            "discards": {
                "children_with_event": len(first_events),
                "children_without_dated_placement": first_events["FIRST_EVENT"].null_count(),
            },
            "n_discards": discard_stats["n_population_before_discard"] - len(population),
        }
    )
    return population, discard_stats


def find_close_births(
    value,
    operator,
    table,
    match_on,
    mom_column,
    birth_id_column,
    delivery_date_column,
    population,
    population_key_column,
):
    population = set(population.get_column(population_key_column))
    py_operator = get_python_operator(operator)
    table_path = table
    table = load_table(table, columns=[match_on, mom_column, birth_id_column, delivery_date_column])
    logging.debug(f"Table rows total: {len(table)} for table: {table_path}")

    table = table.with_columns(pl.col(delivery_date_column).str.to_date())
    table = table.sort([mom_column, delivery_date_column])

    table = table.with_columns(
        diff=pl.col(delivery_date_column).diff().over(mom_column),
        prev_child_ID=pl.col(match_on).shift(1).over(mom_column),
        prev_child_birth_ID=pl.col(birth_id_column).shift(1).over(mom_column),
    )
    # Filter to find children with siblings born less than 40 weeks apart
    close_siblings = table.filter(
        (py_operator(pl.col("diff").dt.total_days(), value)) & (pl.col(birth_id_column) != pl.col("prev_child_birth_ID"))
    )
    close_siblings = close_siblings.filter(pl.col(match_on).rechunk().is_in(population))

    # Get the CPR_BARN values to exclude
    siblings_to_exclude = set(close_siblings[match_on]) | set(close_siblings["prev_child_ID"])
    return siblings_to_exclude


def find_duplicated_ids(
    table,
    match_on,
    id_columns,
    population,
    population_key_column,
    min_count=2,
    ignore_null_ids=False,
    count_distinct_children=False,
):
    """IDs whose id_columns group has at least min_count rows, or distinct IDs with count_distinct_children."""
    population = set(population.get_column(population_key_column))
    table_path = table
    table = load_table(table, columns=[match_on, id_columns])
    logging.debug(f"Table rows total: {len(table)} for table: {table_path}")
    id_columns = [id_columns] if isinstance(id_columns, str) else list(id_columns)
    if ignore_null_ids:
        table = table.drop_nulls(id_columns)
    if count_distinct_children:
        table = table.unique([match_on, *id_columns])
    duplicated_ids = table.filter(pl.len().over(id_columns) >= min_count)
    duplicated_ids = duplicated_ids.filter(pl.col(match_on).rechunk().is_in(population))
    logging.debug(
        f"Table rows / unique IDs matching population IDs: {len(table)} / {table[match_on].n_unique()} \
            after filtering on {match_on}"
    )
    duplicated_ids = set(duplicated_ids[match_on])
    return duplicated_ids


def find_pregnancy_start(table, birth_date_col, GA_days_col, pregnancy_start_col):
    table = table.with_columns(
        (
            pl.col(birth_date_col).cast(pl.Date, strict=False)
            - pl.duration(days=pl.col(GA_days_col).cast(pl.Int64, strict=False))
        ).alias(pregnancy_start_col)
    )
    return table


def find_GA_days(table, GA_weeks_col, GA_days_col):
    weeks = pl.col(GA_weeks_col).cast(pl.String).str.extract(r"(?i)(\d+)\s*w", group_index=1).cast(pl.Int64, strict=False)
    days = (
        pl.col(GA_weeks_col)
        .cast(pl.String)
        .str.extract(r"(?i)w\s*(\d+)\s*d", group_index=1)
        .cast(pl.Int64, strict=False)
        .fill_null(0)
    )
    table = table.with_columns((weeks * 7 + days).alias(GA_days_col))
    return table


def find_GA_weeks(table, GA_days_col, GA_weeks_col):
    table = table.with_columns((pl.col(GA_days_col).cast(pl.Int64, strict=False) / 7).alias(GA_weeks_col))
    return table


def find_date_at_GA(table, birth_date_col, GA_days_col, GA_number, date_col):
    GA_difference = pl.col(GA_days_col).cast(pl.Int64, strict=False) - int(GA_number)
    table = table.with_columns(
        (pl.col(birth_date_col).cast(pl.Date, strict=False) - pl.duration(days=GA_difference)).alias(date_col)
    )
    return table


def find_GA_at_date(table, birth_date_col, GA_days_col, study_date_col, GA_at_date_col):
    """GA in days at `study_date_col`, from GA at birth and birth date."""
    birth_d = convert_to_date(birth_date_col)
    study_d = convert_to_date(study_date_col)
    days_to_birth = (birth_d - study_d).dt.total_days()
    table = table.with_columns((pl.col(GA_days_col).cast(pl.Int64, strict=False) - days_to_birth).alias(GA_at_date_col))
    return table


def age_in_years(birth_date, date):
    """Whole years from birth_date to date."""
    had_birthday = (date.dt.month() > birth_date.dt.month()) | (
        (date.dt.month() == birth_date.dt.month()) & (date.dt.day() >= birth_date.dt.day())
    )
    return date.dt.year() - birth_date.dt.year() - (~had_birthday).cast(pl.Int64)


def find_maternal_age(
    table,
    m_table_path,
    maternal_birth_date_col: str,
    maternal_id_col: str,
    baby_birth_date_col: str,
    key_column: str,
    maternal_age_col: str,
    population_maternal_id_col: str = "m_cpr",
):
    base_cols = table.columns
    m_table = load_table(m_table_path, columns=[maternal_id_col, maternal_birth_date_col]).select(
        [maternal_id_col, maternal_birth_date_col]
    )
    m_table = m_table.unique(subset=[maternal_id_col], keep="first")

    merged = table.join(m_table, left_on=population_maternal_id_col, right_on=maternal_id_col, how="left")

    # Normalize both to `Date` (accept "YYYY-MM-DD" or "YYYY-MM-DD HH:MM:SS"; drop time).
    baby_d = convert_to_date(baby_birth_date_col)
    mom_d = convert_to_date(maternal_birth_date_col)
    merged = merged.with_columns(age_in_years(mom_d, baby_d).cast(pl.Int64, strict=False).alias(maternal_age_col))
    # Keep only original columns + the newly created age column.
    return merged.select(base_cols + [maternal_age_col])


def extract_filtered_values_from_source(
    main_table,
    *,
    table,
    left_on,
    right_on,
    target_col,
    date_col,
    min_date,
    max_date,
    filters,
    new_col_name,
    dtype,
    allow_duplicates=False,
):
    filter_cols = [f.column for f in filters or []]
    used = [left_on, right_on, target_col, date_col, min_date.get("date_col"), max_date.get("date_col"), *filter_cols]
    table = load_table(table, strict=False, columns=used)

    for filter in filters or []:
        py_operator = get_python_operator(filter.operator)
        table = table.filter(py_operator(pl.col(filter.column), filter.value))

    tmp_table = select_present(main_table, used).join(
        table,
        left_on=left_on,
        right_on=right_on,
        how="left",
    )

    event_d = convert_to_date(date_col)
    lo = date_bound_expr(**min_date)
    if lo is not None:
        tmp_table = tmp_table.filter(event_d >= lo)
    hi = date_bound_expr(**max_date)
    if hi is not None:
        tmp_table = tmp_table.filter(event_d <= hi)

    pl_dtype = dtype_from_cfg(dtype)
    tmp_table = tmp_table.filter(pl.col(target_col).cast(pl_dtype, strict=False).is_not_null())

    tmp_table = take_latest_row(tmp_table, left_on, date_col)
    tmp_table = tmp_table.select([left_on, target_col]).rename({target_col: new_col_name})
    if not allow_duplicates:
        return check_duplicates(tmp_table, left_on)
    return tmp_table


def merge_source_specs(table=None, sources=None, **shared):
    """Build per-source arg dicts; `sources` overrides shared fields per entry."""
    keys = ("table", "left_on", "right_on", "target_col", "date_col", "filters")
    if sources is not None:
        specs = []
        for src in sources:
            spec = {k: shared.get(k) for k in keys}
            for k in keys:
                if k in src and src[k] is not None:
                    spec[k] = src[k]
            specs.append(spec)
        return specs
    if table is None:
        raise ValueError("extract_filtered_values requires `table` or `sources`")
    return [{k: shared.get(k) for k in keys} | {"table": table}]


def extract_filtered_values(
    main_table,
    left_on,
    right_on=None,
    target_col=None,
    date_col=None,
    min_date=None,
    max_date=None,
    filters=None,
    new_col_name=None,
    dtype=None,
    allow_duplicates=False,
    table=None,
    sources=None,
):

    specs = merge_source_specs(
        table=table,
        sources=sources,
        left_on=left_on,
        right_on=right_on,
        target_col=target_col,
        date_col=date_col,
        filters=filters,
    )
    for i, spec in enumerate(specs):
        chunk = extract_filtered_values_from_source(
            main_table,
            left_on=left_on,
            right_on=spec["right_on"],
            target_col=spec["target_col"],
            date_col=spec["date_col"],
            min_date=min_date,
            max_date=max_date,
            filters=spec["filters"],
            new_col_name=new_col_name,
            dtype=dtype,
            allow_duplicates=allow_duplicates,
            table=spec["table"],
        )
        fb_col = f"__{new_col_name}_fb"
        if i == 0:
            if new_col_name in main_table.columns:
                main_table = main_table.drop(new_col_name)
            main_table = main_table.join(chunk, on=left_on, how="left")
        else:
            main_table = main_table.join(
                chunk.rename({new_col_name: fb_col}),
                on=left_on,
                how="left",
            )
            main_table = main_table.with_columns(pl.coalesce([pl.col(new_col_name), pl.col(fb_col)]).alias(new_col_name)).drop(
                fb_col
            )
        if not allow_duplicates:
            main_table = check_duplicates(main_table, left_on)
    return main_table


def extract_filtered_conditional_values(
    main_table,
    left_on,
    right_on,
    key_column,
    table,
    target_col,
    date_col,
    min_date,
    max_date,
    filters,
    new_col_name,
    dtype,
    conditions,
    allow_duplicates=False,
):
    filtered_table = extract_filtered_values(
        main_table=main_table,
        table=table,
        left_on=left_on,
        right_on=right_on,
        target_col=target_col,
        date_col=date_col,
        min_date=min_date,
        max_date=max_date,
        filters=filters,
        new_col_name="target_col",
        dtype=dtype,
        allow_duplicates=True,
    )

    # Convert that extracted value into a boolean using `condition`.
    condition_matches = set()
    for condition in conditions:
        py_operator = get_python_operator(condition.operator)
        tmp_table = filtered_table.filter(py_operator(pl.col(condition.column), condition.value))
        print("After filter", len(tmp_table))
        if condition.condition is None:
            last_condition = set(tmp_table[key_column])
        elif condition.condition == "and":
            last_condition = last_condition.intersection(set(tmp_table[key_column]))
        elif condition.condition == "or":
            condition_matches = condition_matches.union(last_condition)
            last_condition = set(tmp_table[key_column])
        else:
            print("wow, weird condition")
    condition_matches = condition_matches.union(last_condition)
    tmp_table = tmp_table.with_columns(pl.col(key_column).rechunk().is_in(list(condition_matches)).alias(new_col_name))
    main_table = main_table.join(
        tmp_table.select([key_column, new_col_name]),
        on=key_column,
        how="left",
    )  # .with_columns(
    #     pl.coalesce([pl.col(f"{new_col_name}_new"), pl.col(new_col_name)])
    #     .alias(new_col_name)
    # ) #.drop(f"{new_col_name}_new")

    # Check for duplicates
    duplicates = main_table[key_column].value_counts().filter(pl.col("count") > 1)
    if duplicates.height > 0 and not allow_duplicates:
        raise ValueError(f"Duplicate entries for key column {key_column}. Examples: {duplicates.head(5)}")
    else:
        main_table = main_table.group_by(key_column).agg(pl.col("*").first())
        assert len(main_table[key_column].unique()) == len(main_table[key_column])
    return main_table


def extract_latest_value_from_source(
    main_table,
    *,
    table,
    left_on,
    right_on,
    target_col,
    new_col_name,
    date_col,
    min_date,
    max_date,
    dtype,
):
    used = [left_on, right_on, target_col, date_col, min_date.get("date_col"), max_date.get("date_col")]
    table = load_table(table, strict=False, columns=used)

    tmp_table = select_present(main_table, used).join(
        table,
        left_on=left_on,
        right_on=right_on,
        how="left",
    )

    event_d = convert_to_date(date_col)
    lo = date_bound_expr(**min_date)
    if lo is not None:
        tmp_table = tmp_table.filter(event_d >= lo)
    hi = date_bound_expr(**max_date)
    if hi is not None:
        tmp_table = tmp_table.filter(event_d <= hi)

    pl_dtype = dtype_from_cfg(dtype)
    tmp_table = tmp_table.filter(pl.col(target_col).cast(pl_dtype, strict=False).is_not_null())

    tmp_table = take_latest_row(tmp_table, left_on, date_col)
    return tmp_table.select([left_on, target_col]).rename({target_col: new_col_name})


def extract_latest_value(
    main_table,
    left_on,
    right_on=None,
    target_col=None,
    new_col_name=None,
    date_col=None,
    min_date=None,
    max_date=None,
    dtype=None,
    allow_duplicates=False,
    table=None,
    sources=None,
):
    specs = merge_source_specs(
        table=table,
        sources=sources,
        left_on=left_on,
        right_on=right_on,
        target_col=target_col,
        date_col=date_col,
        filters=[],
    )
    for i, spec in enumerate(specs):
        chunk = extract_latest_value_from_source(
            main_table,
            table=spec["table"],
            left_on=left_on,
            right_on=spec["right_on"],
            target_col=spec["target_col"],
            new_col_name=new_col_name,
            date_col=spec["date_col"],
            min_date=min_date,
            max_date=max_date,
            dtype=dtype,
        )
        fb_col = f"__{new_col_name}_fb"
        if i == 0:
            if new_col_name in main_table.columns:
                main_table = main_table.drop(new_col_name)
            main_table = main_table.join(chunk, on=left_on, how="left")
        else:
            main_table = main_table.join(
                chunk.rename({new_col_name: fb_col}),
                on=left_on,
                how="left",
            )
            main_table = main_table.with_columns(pl.coalesce([pl.col(new_col_name), pl.col(fb_col)]).alias(new_col_name)).drop(
                fb_col
            )
    return main_table


def find_pregnancies_with_required_views(
    table,
    class_column,
    image_path_column,
    population_image_path_column,
    scan_date_column,
    required_views,
    population,
    population_key_column,
    scan_selection="first",
    keep_images="all",
):
    """Keep children whose scan(s) contain the required views.

    A scan is one child + one scan date. A scan is complete if, for every group in
    required_views ({classes: [...], min: k}), it has at least k different classes of that group.
    scan_selection: "first" -> keep the child if its first scan is complete (cohort F/G);
                    "any"   -> keep the child if any scan is complete (cohort H).
    keep_images:    "all"   -> keep all images of kept children;
                    "complete_scans" -> keep only images from complete scans.
    """
    discard_stats = {"n_population_before_discard": len(population)}
    key, date, path = population_key_column, scan_date_column, population_image_path_column

    preds = load_table(table, columns=[class_column, image_path_column]).select(
        pl.col(image_path_column).alias(path),
        pl.col(class_column).cast(pl.Int64, strict=False).alias("_view"),
    ).unique(subset=path, keep="first")

    scans = (
        population.select(key, date, path)
        .join(preds, on=path, how="left")
        .group_by([key, date])
        .agg(pl.col("_view").drop_nulls().unique().alias("_views"))
    )
    complete = pl.lit(True)
    for group in required_views:
        classes = [int(c) for c in group["classes"]]
        k = int(group.get("min", len(classes)))
        complete = complete & (pl.col("_views").list.eval(pl.element().is_in(classes)).list.sum() >= k)
    scans = scans.with_columns(complete.alias("_complete"))

    if scan_selection == "first":
        first = scans.sort([key, date]).group_by(key, maintain_order=True).first()
        kept = first.filter(pl.col("_complete")).get_column(key)
    elif scan_selection == "any":
        kept = scans.filter(pl.col("_complete")).get_column(key).unique()
    else:
        raise ValueError(f"unknown scan_selection: {scan_selection}")

    if keep_images == "all":
        population = population.filter(pl.col(key).is_in(kept.implode()))
    elif keep_images == "complete_scans":
        good = scans.filter(pl.col("_complete") & pl.col(key).is_in(kept.implode())).select(key, date)
        population = population.join(good, on=[key, date], how="semi")
    else:
        raise ValueError(f"unknown keep_images: {keep_images}")

    logging.info(
        f"find_pregnancies_with_required_views: {population[key].n_unique()} children kept "
        f"(scan_selection={scan_selection}, keep_images={keep_images})"
    )
    discard_stats.update(
        {
            "criteria": "find_pregnancies_with_required_views",
            "discards": "N/A",
            "n_discards": discard_stats["n_population_before_discard"] - len(population),
        }
    )
    return population, discard_stats


def find_images_with_min_mother_age_at_scan(
    population,
    population_key_column,
    min_age=18,
    mother_birthday_column="MOTHER_BIRTHDAY",
    scan_date_column="STUDY_DATE",
):
    """Remove images taken before the mother was min_age. Images of mothers with an unknown birth date are kept."""
    discard_stats = {"n_population_before_discard": len(population)}
    birthday = parse_date(mother_birthday_column)
    unreadable = population.filter(pl.col(mother_birthday_column).is_not_null() & birthday.is_null())
    if len(unreadable) > 0:
        examples = unreadable[mother_birthday_column].unique().head(5).to_list()
        logging.warning(f"{len(unreadable)} rows have a {mother_birthday_column} that is not a date, e.g. {examples}")
    age_at_scan = age_in_years(birthday, pl.col(scan_date_column))
    population = population.filter(birthday.is_null() | (age_at_scan >= min_age))
    discard_stats.update(
        {
            "criteria": "find_images_with_min_mother_age_at_scan",
            "discards": "N/A",
            "n_discards": discard_stats["n_population_before_discard"] - len(population),
        }
    )
    return population, discard_stats


def _parse_date(col: pl.Expr) -> pl.Expr:
    """Parse dates written as 2015-03-04 (or with a time) or as 04MAR2015."""
    s = col.cast(pl.String).str.strip_chars()
    return pl.coalesce(
        s.str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False),
        s.str.to_date("%d%b%Y", strict=False),
    )


def find_mother_lpr2_events(
    event_table,
    event_code_column,
    admission_table,
    codes,
    population,
    population_key_column,
    mother_key_column="CPR_MOR",
    birth_date_column="BIRTHDAY",
    event_date_column="D_INDDTO",
    event_recnum_column="V_RECNUM",
    admission_recnum_column="K_RECNUM",
    admission_person_column="V_CPR",
    type_column=None,
    types=None,
    min_days=-7,
    max_days=42,
):
    """Children whose MOTHER has an LPR2 record with one of the codes, dated min_days..max_days around birth.

    event_table: t_diag (diagnoses) or t_sksube (procedures), joined to admission_table (t_adm) on the record number.
    The event date is taken from whichever table holds event_date_column (D_INDDTO in t_adm, D_ODTO in t_sksube).
    Codes match as prefixes, with and without a leading D (DO73 also finds O73...).
    Returns the set of child IDs (population_key_column).
    """
    codes = [str(c) for c in codes]
    prefixes = list(dict.fromkeys(codes + [c[1:] for c in codes if len(c) > 2 and c[0] == "D" and c[1].isalpha()]))
    ev_cols = [event_recnum_column, event_code_column] + ([type_column] if type_column else [])
    adm_cols = [admission_recnum_column, admission_person_column]
    ev_header = set(pl.read_csv(event_table, n_rows=0, infer_schema=False).columns)
    if event_date_column in ev_header:
        ev_cols.append(event_date_column)
    else:
        adm_cols.append(event_date_column)

    ev = pl.scan_csv(event_table, infer_schema=False).select(ev_cols)
    code = pl.col(event_code_column).str.strip_chars().str.to_uppercase()
    ev = ev.filter(pl.any_horizontal([code.str.starts_with(p) for p in prefixes]))
    if type_column and types:
        ev = ev.filter(pl.col(type_column).str.strip_chars().is_in([str(t) for t in types]))

    mothers = (
        population.select(
            pl.col(population_key_column),
            pl.col(mother_key_column).alias("_mother"),
            _parse_date(pl.col(birth_date_column)).alias("_birth"),
        )
        .drop_nulls(["_mother", "_birth"])
    )
    adm = pl.scan_csv(admission_table, infer_schema=False).select(adm_cols)
    hits = (
        ev.join(adm, left_on=event_recnum_column, right_on=admission_recnum_column, how="inner")
        .collect()
        .join(mothers, left_on=admission_person_column, right_on="_mother", how="inner")
        .with_columns(((_parse_date(pl.col(event_date_column)) - pl.col("_birth")).dt.total_days()).alias("_days"))
        .filter(pl.col("_days").is_between(min_days, max_days))
    )
    matched = set(hits.get_column(population_key_column).unique().to_list())
    logging.info(f"find_mother_lpr2_events: {len(matched)} children matched for codes {codes}")
    return matched


def find_neonatal_stay(
    contacts_table,
    link_table,
    units,
    min_days,
    population,
    population_key_column,
    link_key="DW_EK_Nyfoedt",
    child_id_column="CPRnummer_Barn",
    unit_column="SHAK_Afsnit",
    age_column="Alder_Ind_Dage",
    max_start_age_days=28,
    first_contact_max_age_days=1,
    count="nights",
):
    """Children with a neonatal stay of at least min_days (LPR3, 2019+).

    count: "nights" (end date - start date, as mfr SENGEDAGE counts bed days; default) or "hours" (end - start time / 24).

    Contacts in the given units that start at age 0..max_start_age_days are summed (end - start, in days),
    for children who have at least one such contact starting at age 0..first_contact_max_age_days
    (an admission from birth). Returns the set of child IDs (population_key_column).
    """
    units = [str(u) for u in units]

    def ts(d, t):
        return (
            pl.col(d).str.slice(0, 10) + " " + pl.col(t).fill_null("00:00:00").str.slice(0, 8)
        ).str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False)

    k = (
        pl.scan_csv(contacts_table, infer_schema=False)
        .select(link_key, unit_column, age_column, "StartDato_Kontakt", "StartTidspunkt_Kontakt",
                "SlutDato_Kontakt", "SlutTidspunkt_Kontakt")
        .with_columns(pl.col(age_column).cast(pl.Int32, strict=False).alias("_age"))
        .filter(pl.col(unit_column).str.strip_chars().is_in(units) & pl.col("_age").is_between(0, max_start_age_days))
        .with_columns(
            (
                (pl.col("SlutDato_Kontakt").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False)
                 - pl.col("StartDato_Kontakt").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False)).dt.total_days()
                if count == "nights" else
                (ts("SlutDato_Kontakt", "SlutTidspunkt_Kontakt") - ts("StartDato_Kontakt", "StartTidspunkt_Kontakt"))
                .dt.total_minutes() / 1440
            ).alias("_days")
        )
        .collect()
    )
    from_birth = k.filter(pl.col("_age") <= first_contact_max_age_days).select(link_key).unique()
    stay = (
        k.join(from_birth, on=link_key, how="semi")
        .group_by(link_key)
        .agg(pl.col("_days").clip(lower_bound=0).sum().alias("_los"))
        .filter(pl.col("_los") >= min_days)
    )
    link = pl.scan_csv(link_table, infer_schema=False).select(link_key, child_id_column).collect()
    ids = stay.join(link, on=link_key, how="inner").get_column(child_id_column)
    keys = set(population.get_column(population_key_column).to_list())
    matched = set(ids.to_list()) & keys
    logging.info(f"find_neonatal_stay: {len(matched)} children with a neonatal stay >= {min_days} days")
    return matched

def find_images_in_scan_years(population, population_key_column, year_from=None, year_to=None, scan_date_column="STUDY_DATE"):
    """Keep images with a scan year from year_from to year_to, both included. None is no limit."""
    discard_stats = {"n_population_before_discard": len(population)}
    year = pl.col(scan_date_column).dt.year()
    if year_from is not None:
        population = population.filter(year >= year_from)
    if year_to is not None:
        population = population.filter(year <= year_to)
    discard_stats.update(
        {
            "criteria": "find_images_in_scan_years",
            "discards": "N/A",
            "n_discards": discard_stats["n_population_before_discard"] - len(population),
        }
    )
    return population, discard_stats


def keep_one_row_per_image(population, population_key_column, image_path_column="FILE_PATH"):
    """Keep one row per image, the one of the child whose ID sorts first, e.g. for twins."""
    discard_stats = {"n_population_before_discard": len(population)}
    population = population.sort([image_path_column, population_key_column])
    population = population.unique(subset=image_path_column, keep="first", maintain_order=True)
    discard_stats.update(
        {
            "criteria": "keep_one_row_per_image",
            "discards": "N/A",
            "n_discards": discard_stats["n_population_before_discard"] - len(population),
        }
    )
    return population, discard_stats
