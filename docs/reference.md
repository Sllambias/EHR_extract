# Reference — operators and custom functions

## Operators

Used by `conditional_criteria` ([extract.py](extract.md)), `conditional_bool_criteria`
([table.md](table.md)) and the per-table `filters` of `split_tables_on_hashes.py`
([filter_tables.md](filter_tables.md#row-filters-and-time-windows)). Defined at
[utils.py:97-132](../EHR_extract/utils/utils.py#L97-L132).

| Operator | `value` | Casts the column to |
|---|---|---|
| `==`, `!=` | a string | **String** |
| `>`, `<`, `>=`, `<=` | a number | **Float64** |
| `between` | `[low, high]`, inclusive | **Float64** |
| `in`, `not_in` | a list | — |
| `startswith` | a string | — |
| `startswith_any` | a list of prefixes | String |
| `missing`, `not missing`, `not_null` | unused, leave blank | — |
| `is_true`, `is_false` | unused, leave blank | Boolean |

The casts are the two easy mistakes:

- `==` and `!=` cast the column to String, so a numeric `value` **raises**
  (`cannot compare string with numeric type`). Quote it: `value: "1"`, not `value: 1`.
- `>`, `<`, `>=`, `<=` and `between` cast the column to Float64, turning non-numeric cells into
  nulls, which then silently fail the comparison instead of erroring.
- An empty cell fails every comparison, including `!=`: a row with no `Diagnose` does not pass
  `Diagnose != "X"`.

Omitting `operator` entirely in a `standard` condition matches every row whose `match_on` is in the
population — i.e. "present in this table at all".

## Custom functions for extract.py

Registered at [extract.py:44-56](../EHR_extract/extract.py#L44-L56). `population` and
`population_key_column` are injected by the script — never put them in `args`.

Where each is legal depends on what it returns.

### In `conditional_criteria` — return a set of IDs

Because they return only IDs, `retrieve` ([extract.md](extract.md#adding-a-column-instead-of-filtering))
works on standard conditions only.

| Function | `args` |
|---|---|
| `find_close_births` | `value`, `operator`, `table`, `match_on`, `mom_column`, `birth_id_column`, `delivery_date_column` |
| `find_duplicated_ids` | `table`, `match_on`, `id_columns`, optional `min_count` (default 2), `ignore_null_ids` (default `False`: rows with an empty id column form a group too), `count_distinct_children` (default `False`: counts rows, not distinct `match_on`) |
| `match_events_with_child` | `sources`, as for `find_images_before_event` ([below](#in-imaging_matching_criteria--return-population-discard_stats)). A child matches if any source has an event in its `time_window`. Events without a readable date do not count |
| `match_years_with_child_cpr_on_birthdate` | `date_start`, `date_end` (both `"DDMMYYYY"`), `value_table_path`, `value_time_column`, `value_child_cpr_column` |
| `match_value_with_child_cpr_on_birthdate` | `operator`, `value`, `value_table_path`, `value_column`, `value_time_column`, `value_mother_cpr_column`, `population_mother_cpr_column`, `population_child_cpr_column`, `population_birth_column`, `population_gestational_age_column`, optional `include_days_after_birth` (default 0) |
| `match_value_with_child_cpr_on_birth_id` | `operator`, `value`, `value_table_path`, `value_column`, `value_table_birth_id_column`, `mapping_table_path`, `mapping_table_birth_id_column`, `mapping_table_child_cpr_column` |
| `match_value_with_child_cpr_on_lpr_id_to_mom_cpr_to_birthdate` | as `..._on_birthdate` plus `value_id_column`, `mapping_table_path`, `mapping_table_id_column`, `mapping_table_mom_cpr_column`, `population_mom_cpr_column` |

The three `match_value_*` functions exist because maternal records carry no child ID. Each is a
different route from a maternal row back to a child: via the mother's CPR and the birth date, via a
birth ID, or via an LPR contact ID mapped to the mother's CPR and then the birth date. Pick the one
whose join keys your source table actually has.

Their `operator` is `[op, any]` or `[op, all]`: a child matches if any or all of its rows pass `op`.
Rows where `op` gives null (an empty cell) are skipped. A child with no rows never matches, so
`[not_in, all]` does not mean "has no such record". Use `[in, any]` with `and_not` for that
([extract.md](extract.md#the-indentation-is-deliberate)).

### In `imaging_matching_criteria` — return `(population, discard_stats)`

| Function | `args` |
|---|---|
| `find_images_within_time_windows` | `scan_date_column`, `image_path_column`, `min_diff_days_scan_to_delivery`, `max_diff_days_scan_to_delivery`, `min_ga_in_days_at_scan`, `max_ga_in_days_at_scan`, optional `population_delivery_date_column` (default `BIRTHDAY`), `population_ga_in_days_at_delivery_column` (default `GA`), `add_columns` (default `False`; `True` keeps the columns `scan_to_delivery` and `ga_at_scan`, in days) |
| `find_images_before_event` | `sources` (list, see below), optional `keep_same_day` (default `False`), `study_date_column` (default `STUDY_DATE`). Keeps a child's images taken before its earliest placement date. A child with events but no placement date loses all its images; a child without events keeps them all |
| `find_images_with_min_mother_age_at_scan` | optional `min_age` (default 18), `mother_birthday_column` (default `MOTHER_BIRTHDAY`, e.g. from an `add_column` criterion), `scan_date_column` (default `STUDY_DATE`). Images of mothers with an unknown birth date are kept |
| `find_images_in_scan_years` | optional `year_from`, `year_to` (both included, `null` = no limit), `scan_date_column` (default `STUDY_DATE`) |
| `keep_one_row_per_image` | optional `image_path_column` (default `FILE_PATH`). Twins share their mother's images; keeps the row of the child whose ID sorts first |
| `find_images_with_one_region` | `columns` (list). Drops images where any of the columns holds a list of values, e.g. `[0.01, 0.02]` in `PDX` for a flow image with two regions |
| `find_images_with_predicted_classes` | `table`, `image_path_column`, `population_image_path_column`, and one or both of: `class_column` with `classes` (list), keeping images whose class is in `classes`; `confidence_column` with `confidence_threshold`, keeping images whose value is above the threshold (empty or non-numeric values do not pass) |

Using one of these in `conditional_criteria`, or one of the set-returning functions in
`imaging_matching_criteria`, will fail — the return types are not interchangeable.

Each `find_images_before_event` source has `table` (a path or a `table1`/`table2` join), `match_on` (its ID
column), `population_column` (the population column it matches, e.g. `CPR_MOR` or `CPR_BARN`), `code_column`,
`operator` (`in` or `startswith_any`), `codes` (a list), and optional `date_column`, `date_is_placement`
(default `True`) and `time_window` (`min_date`/`max_date` as in `time_conditionals`). A source matched on
another column than `population_key` needs a `time_window`, so that a mother's event only counts for the
pregnancy it falls in. Events without a readable date count for every pregnancy they match.

### Not called directly

- `match_images_with_child` — invoked automatically by the `imaging_table` block.
- `merge_population_on` — registered, but returns a DataFrame rather than a set of IDs and is used by
  no config in the repo.

## Custom functions for table.py

Registered at [table.py:37-47](../EHR_extract/table.py#L37-L47), split across two blocks.

### In `base_table.add_columns`

Row-wise derivations on the table being built. `table` is injected.

| Function | `args` |
|---|---|
| `find_GA_days` | `GA_weeks_col`, `GA_days_col` — parses `"38w 2d"`-style strings to total days |
| `find_GA_weeks` | `GA_days_col`, `GA_weeks_col` — days ÷ 7 |
| `find_pregnancy_start` | `birth_date_col`, `GA_days_col`, `pregnancy_start_col` |
| `find_date_at_GA` | `birth_date_col`, `GA_days_col`, `GA_number`, `date_col` — the calendar date at a given GA |
| `find_GA_at_date` | `birth_date_col`, `GA_days_col`, `study_date_col`, `GA_at_date_col` — the GA on a given date |
| `find_maternal_age` | `m_table_path`, `maternal_birth_date_col`, `maternal_id_col`, `baby_birth_date_col`, `key_column`, `maternal_age_col`, optional `population_maternal_id_col` (default `m_cpr`) |

### In `custom_extract_criteria`

`main_table`, `min_date`, `max_date` and `allow_duplicates` are injected from `time_window`.

| Function | `args` |
|---|---|
| `extract_latest_value` | `left_on`, and either `table` or `sources`; `right_on`, `target_col`, `new_col_name`, `date_col`, `dtype` |
| `extract_filtered_values` | as above plus `filters` — a list of `{column, operator, value}` applied to the source before the latest value is taken |
| `extract_filtered_conditional_values` | as above plus `key_column` and `conditions` |

`sources` is a list of per-source overrides sharing the top-level fields, so one output column can be
filled from several tables:

```yaml
args:
  left_on: b_cpr
  right_on: BABY_CPR
  target_col: Para
  new_col_name: current_parity
  date_col: "Kontakt dato"
  sources:
    - table: ${paths.input_dir_SP}/Mor - Obstetrisk Historik DEL 1.csv
    - table: ${paths.input_dir_SP}/Mor - Obstetrisk Historik DEL 2.csv
      date_col: Dato        # overrides the shared value for this source only
```

Any `table` above may be a nested join spec instead of a path — see
[table.md](table.md#nested-joins).
