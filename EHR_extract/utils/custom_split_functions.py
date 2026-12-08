import logging
import numpy as np
import os
import polars as pl
import yaml
from datetime import datetime
from EHR_extract.extract import handle_standard_condition
from EHR_extract.utils.custom_find_functions import (
    parse_date,
    find_images_with_predicted_classes,
    find_images_within_time_windows,
    match_images_with_child,
    match_value_with_child_cpr_on_birthdate,
)
from EHR_extract.utils.utils import merge_composed_population_tables, merge_population_tables
from sklearn.model_selection import KFold

custom_functions = {
    "find_images_within_time_windows": find_images_within_time_windows,
    "find_images_with_predicted_classes": find_images_with_predicted_classes,
    "match_images_with_child": match_images_with_child,
    "match_value_with_child_cpr_on_birthdate": match_value_with_child_cpr_on_birthdate,
}


def preterm_custom1(cfg, population):
    population = merge_population_tables(cfg.tables, population=population, strict=True)
    population = merge_composed_population_tables(population, cfg.population_key, cfg.composed_tables)
    img_population = match_images_with_child(
        table_cfg=cfg.imaging_table,
        population=population,
    )

    # First get all hashed CPRs with cervix scan within week range
    for custom_cfg in cfg.get("imaging_matching_criteria", {}):
        fn = custom_functions[custom_cfg.function]
        args = custom_cfg.args
        cervix_images_within_timerange, _ = fn(
            **args,
            population=img_population,
            population_key_column=cfg.population_key,
        )

    # Then get all parity 1 IDs
    for criterion in cfg.get("conditional_criteria", {}):
        criterion_population = set()
        for condition in criterion.conditions:
            if "standard" in condition.keys():
                matched_ids = handle_standard_condition(condition, population, "CPR_BARN", "CPR_BARN", False)
                conditional = condition.standard
            elif "custom" in condition.keys():
                fn = custom_functions[condition.function]
                args = condition.args
                matched_ids = fn(**args, population=population, population_key_column="CPR_BARN")
                conditional = condition.custom

            if conditional is None:
                current_condition_population = matched_ids
            elif conditional == "and":
                current_condition_population = current_condition_population.intersection(matched_ids)
            elif conditional == "or":
                criterion_population = criterion_population.union(current_condition_population)
                current_condition_population = matched_ids
            else:
                logging.warn("wow, weird condition")

        parity1_child_ids = criterion_population.union(current_condition_population)
        parity1_population = population.filter(pl.col("CPR_BARN").is_in(parity1_child_ids))

    positives_intersection = parity1_population.join(cervix_images_within_timerange, on=["CPR_BARN", "CPR_MOR"])
    test_population = set(positives_intersection[cfg.population_key])

    print(
        f"Positives from img criteria: {len(set(cervix_images_within_timerange[cfg.population_key]))}. Positives from EHR criteria: {len(set(parity1_population[cfg.population_key]))}. Intersection: {len(test_population)}"
    )
    train_population = set(population[cfg.population_key])
    train_population.difference_update(test_population)

    print(f"Made train split of len: {len(train_population)} and test split of len {len(test_population)}")
    assert len(test_population & train_population) == 0, "polution between train & test"

    train_df = pl.DataFrame({cfg.population_key: list(train_population)})
    test_df = pl.DataFrame({cfg.population_key: list(test_population)})

    return train_df, test_df


def kfold(cfg, population):
    timestamp = datetime.today().strftime("%Y-%m-%d")

    population = merge_population_tables(cfg.tables, population=population, strict=True)

    kf = KFold(n_splits=cfg.folds, shuffle=True)
    set_of_hashes = np.array(list(set(population[cfg.population_key])))
    print("Population size: ", len(set_of_hashes))
    test_ids = []

    for i, (train_index, test_index) in enumerate(kf.split(set_of_hashes)):
        print(f"Fold {i}:")
        print(f"  Train: index={len(train_index)}")
        print(f"  Test:  index={len(test_index)}")
        train_df = pl.DataFrame({cfg.population_key: set_of_hashes[train_index]})
        test_df = pl.DataFrame({cfg.population_key: set_of_hashes[test_index]})

        train_output_path = os.path.join(cfg.output_dir, f"train_split_fold{i}_{timestamp}.csv")
        test_output_path = os.path.join(cfg.output_dir, f"test_split_fold{i}_{timestamp}.csv")

        if os.path.exists(train_output_path) or os.path.exists(test_output_path):
            logging.warning(
                "SPLITS WITH IDENTICAL NAMES ALREADY EXIST. WILL NOT SAVE THE CURRENTLY GENERATED SPLITS."
                "If this is intended manually delete the old splits or change the name/version of the current."
            )
        else:
            train_df.write_csv(train_output_path, separator=",")
            test_df.write_csv(test_output_path, separator=",")

        test_ids.append(test_index.tolist())

    test_ids = [val for sublist in test_ids for val in sublist]
    assert len(set(test_ids)) == len(set_of_hashes), "something funky happened here"


def normalise_institution(name):
    """Institution name in a form that is easy to compare: lower case, no spaces at the ends, and every run
    of spaces inside the name turned into one space.
    E.g. "HERLEV HOSPITAL  FØTALMEDICIN" and "Herlev Hospital Føtalmedicin" both give "herlev hospital føtalmedicin".
    (casefold() is a stronger lower(), which also handles letters such as the Danish Ø.)"""
    return " ".join(("" if name is None else str(name)).casefold().split())


def _test_hospital_institutions(th, per_institution):
    """Institution names (as written in the image database) of the test hospitals, and of unknown sites.
    th: the config's test_hospitals block (mapping_file, sites, institutions).
    per_institution: one row per institution name in the image database, with its images and mothers.
    Returns (test hospital names, unknown names). Unknown = the name is empty, not in the mapping, or mapped
    with site: null (the mapping's way of saying the name does not identify a hospital, e.g. a scanner vendor).
    Used by test_hospitals and hospital_and_random_test_sets."""
    sites = set(th.get("sites") or [])
    raw_institutions = {normalise_institution(n) for n in (th.get("institutions") or [])}
    names = set()           # institution names (as written in the image database) of the test hospitals
    site_of = {}            # normalised institution name -> site, from the mapping
    if th.get("mapping_file"):
        with open(th.mapping_file, encoding="utf-8") as f:
            mapping = yaml.safe_load(f) or {}
        conflicts = []
        for name, entry in mapping.items():
            entry = entry if isinstance(entry, dict) else {}
            site = entry["site"] if "site" in entry else ("" if name is None else str(name))
            norm = normalise_institution(name)
            if norm in site_of and site_of[norm] != site:
                conflicts.append(f"'{name}' -> {site} (another spelling already maps to {site_of[norm]})")
            site_of.setdefault(norm, site)
        if conflicts:
            raise ValueError("test_hospitals: mapping entries that differ only in case or spaces point to DIFFERENT "
                             "sites - fix the mapping: " + "; ".join(conflicts))
    if sites:
        if not site_of:
            raise ValueError("test_hospitals: 'sites' needs 'mapping_file' (institution_mapping.yaml)")
        unknown = sites - set(site_of.values())
        if unknown:
            raise ValueError(f"test_hospitals: sites {sorted(unknown)} are not in {th.mapping_file}")

    unmapped = []
    unknown_names = set()
    for row in per_institution.iter_rows(named=True):
        norm = normalise_institution(row["institution"])
        if norm in raw_institutions or site_of.get(norm) in sites:
            names.add(row["institution"])
        elif site_of and norm not in site_of:
            unmapped.append(row)
            unknown_names.add(row["institution"])
        elif not norm or (norm in site_of and site_of[norm] is None):
            unknown_names.add(row["institution"])
    if unmapped:
        unmapped.sort(key=lambda r: r["images"], reverse=True)
        n_img = sum(r["images"] for r in unmapped)
        logging.warning(f"test_hospitals: {len(unmapped)} institution name(s) with {n_img:,} images are NOT in "
                        f"{th.mapping_file}; they are not treated as a test hospital. Check that none of them "
                        f"belongs to a held-out hospital (largest first):")
        for r in unmapped[:50]:
            logging.warning(f"    {str(r['institution'])!r:<60} {r['images']:>10,} images  {r['mothers']:>8,} mothers")
        if len(unmapped) > 50:
            logging.warning(f"    ... and {len(unmapped) - 50} more")
        print(f"Institution names NOT in the mapping: {len(unmapped)} ({n_img:,} images) - listed in the log")
    return names, unknown_names


def test_hospitals(cfg, population):
    """Train / test split of MOTHERS where every mother with at least one image at one of the chosen
    hospitals goes to the TEST set, with all her data (all her images, at every hospital and in every
    pregnancy, because the cohorts are split on the mother). Optionally united with an existing test split.

    cfg (the split config's population block):
      population_key:      CPR_MOR
      tables:              tables listing the mothers (mfr, nyfoedte); the mothers of imaging_table are added
      imaging_table:       table + columns {CPR_MOR: <mother column>, INSTITUTION_NAME: <institution column>}
      test_hospitals:
        mapping_file:      institution_mapping.yaml (needed for `sites`)
        sites:             site names from the mapping (all raw spellings of that hospital)
        institutions:      raw institution names
      previous_test_split: (optional) an existing test split CSV whose mothers stay in the test set
    Returns two tables with one column, population_key: the train mothers and the test mothers.
    """
    key = cfg.population_key
    population = merge_population_tables(cfg.tables, population=population, strict=False)
    all_mothers = set(population.get_column(key).drop_nulls().to_list())

    img = cfg.imaging_table
    mother_col, inst_col = img.columns[key], img.columns["INSTITUTION_NAME"]
    images = (pl.scan_csv(img.table, infer_schema=False)
                .select(pl.col(mother_col).alias(key), pl.col(inst_col).alias("institution")))
    pairs, per_institution = pl.collect_all([
        images.unique(),                                                # mother x institution pairs
        images.group_by("institution").agg(pl.len().alias("images"),   # images and mothers per institution name
                                           pl.col(key).n_unique().alias("mothers")),
    ], engine="streaming")
    all_mothers |= set(pairs.get_column(key).drop_nulls().to_list())     # mothers with images belong to the population too

    names, _ = _test_hospital_institutions(cfg.test_hospitals, per_institution)
    if not names:
        raise ValueError("test_hospitals: no institution name in the image database matches the chosen hospitals")

    at_hospitals = pairs.filter(pl.col("institution").is_in(list(names)))
    hospital_mothers = set(at_hospitals.get_column(key).drop_nulls().to_list())
    also_elsewhere = pairs.filter(pl.col(key).is_in(list(hospital_mothers)) & ~pl.col("institution").is_in(list(names)))
    test_population = set(hospital_mothers)
    logging.info(f"test_hospitals: institution names {sorted(str(n) for n in names)}")
    print(f"Mothers with >= 1 image at the test hospitals: {len(hospital_mothers):,} "
          f"(of whom {also_elsewhere.get_column(key).n_unique():,} also have images at other hospitals: "
          f"all their data goes to TEST)")

    previous = cfg.get("previous_test_split")
    if previous:
        previous_mothers = set(pl.read_csv(previous, infer_schema_length=0).get_column(key).drop_nulls().to_list())
        print(f"Mothers from the previous test split {os.path.basename(previous)}: {len(previous_mothers):,} "
              f"({len(previous_mothers - hospital_mothers):,} not already in the test set)")
        test_population |= previous_mothers

    train_population = all_mothers - test_population
    print(f"Made train split of len: {len(train_population)} and test split of len {len(test_population)}")
    assert len(test_population & train_population) == 0, "polution between train & test"  # check for set polution

    train_df = pl.DataFrame({key: sorted(train_population)}, schema={key: pl.String})
    test_df = pl.DataFrame({key: sorted(test_population)}, schema={key: pl.String})
    return train_df, test_df
    

def hospital_and_random_test_sets(cfg, population):
    """Several test sets of MOTHERS in one split (all data of a mother is always in exactly one group):

      test set 1: mothers with >= 1 image at a test hospital taken in or after recent_from_year
      test set 2: mothers with >= 1 image at a test hospital, any year (includes test set 1)
      test set 3, 4, ...: random test sets of the mothers NOT in test set 2 or in the unknown-hospital set.
                  Every fraction in random_test_sets is a fraction of that SAME remainder (e.g. [0.15, 0.15]
                  gives two sets of equal size, each 15% of the remaining mothers); the sets do not overlap.
      last test set (unknown hospitals): mothers NOT in test set 2 with >= 1 image whose institution is
                  unknown: empty, not in the mapping, or mapped with site: null (e.g. a scanner vendor).
                  Such an image may come from a held-out hospital, so these mothers are kept out of train.
      train:      all other mothers

    cfg (the split config's population block): as for test_hospitals (population_key, tables, imaging_table,
    test_hospitals), plus
      imaging_table.columns.STUDY_DATE: the image date column (for recent_from_year)
      recent_from_year: first scan year of test set 1 (e.g. 2016)
      random_test_sets: fractions of the random test sets, e.g. [0.15, 0.15] (together at most 1)
      random_seed:      seed of the random draw (same seed + same data = same split)
    Returns ONE table with one row per mother:
      population_key, split (train | test_hospitals_recent | test_hospitals_older | test_random_1 | ...
                             | test_unknown_hospitals),
      test_set_1, test_set_2, ... (True / False: whether the mother belongs to that test set)
    """
    key = cfg.population_key
    fractions = [float(f) for f in cfg.random_test_sets]
    assert all(f > 0 for f in fractions) and sum(fractions) <= 1, (
        f"hospital_and_random_test_sets: random_test_sets must be fractions > 0 that add up to at most 1, got {fractions}")
    population = merge_population_tables(cfg.tables, population=population, strict=False)
    all_mothers = set(population.get_column(key).drop_nulls().to_list())

    # mother, institution and scan year of every image in the image database (3 columns, read lazily)
    img = cfg.imaging_table
    images = (pl.scan_csv(img.table, infer_schema=False)
                .select(pl.col(img.columns[key]).alias(key), pl.col(img.columns["INSTITUTION_NAME"]).alias("institution"),
                        parse_date(img.columns["STUDY_DATE"]).dt.year().alias("year")))
    pairs, per_institution = pl.collect_all([
        images.unique(),                                                # mother x institution x year
        images.group_by("institution").agg(pl.len().alias("images"),   # images and mothers per institution name
                                           pl.col(key).n_unique().alias("mothers")),
    ], engine="streaming")
    all_mothers |= set(pairs.get_column(key).drop_nulls().to_list())     # mothers with images belong to the population too

    # ---- the hospital test sets
    if not cfg.test_hospitals.get("mapping_file"):
        raise ValueError("hospital_and_random_test_sets: test_hospitals.mapping_file is required (to find unknown sites)")
    names, unknown_names = _test_hospital_institutions(cfg.test_hospitals, per_institution)
    if not names:
        raise ValueError("hospital_and_random_test_sets: no institution name in the image database matches the chosen hospitals")
    at_hospitals = pairs.filter(pl.col("institution").is_in(list(names)) & pl.col(key).is_not_null())
    recent_from_year = int(cfg.recent_from_year)
    no_year = at_hospitals.filter(pl.col("year").is_null()).height
    if no_year:
        logging.warning(f"hospital_and_random_test_sets: {no_year} mother x institution rows at the test hospitals have no "
                        f"readable scan date: they count for the all-years hospital test set only")
    hospital_all = set(at_hospitals.get_column(key).to_list())                                                 # test set 2
    hospital_recent = set(at_hospitals.filter(pl.col("year") >= recent_from_year).get_column(key).to_list())   # test set 1

    is_unknown = pl.col("institution").is_in([n for n in unknown_names if n is not None])
    if None in unknown_names:
        is_unknown = is_unknown | pl.col("institution").is_null()
    unknown_mothers = set(pairs.filter(is_unknown & pl.col(key).is_not_null()).get_column(key).to_list()) - hospital_all

    # ---- the random test sets: each a fraction of the SAME remainder, drawn without overlap
    # (one random order of the remaining mothers, cut into consecutive pieces of the requested sizes)
    remaining = sorted(all_mothers - hospital_all - unknown_mothers)
    sizes = [int(len(remaining) * f) for f in fractions]
    order = np.random.default_rng(seed=cfg.random_seed).permutation(len(remaining))
    random_sets, offset = [], 0
    for size in sizes:
        random_sets.append({remaining[i] for i in order[offset:offset + size]})
        offset += size
    train = set(remaining) - set().union(*random_sets)

    # ---- one row per mother: its group and the test sets it belongs to
    groups = ([("test_hospitals_recent", hospital_recent), ("test_hospitals_older", hospital_all - hospital_recent)]
              + [(f"test_random_{i + 1}", r) for i, r in enumerate(random_sets)]
              + [("test_unknown_hospitals", unknown_mothers), ("train", train)])
    assignment = pl.concat([pl.DataFrame({key: sorted(m), "split": [g] * len(m)}, schema={key: pl.String, "split": pl.String})
                            for g, m in groups])
    test_sets = [hospital_recent, hospital_all] + random_sets + [unknown_mothers]
    assignment = assignment.with_columns([pl.col(key).is_in(list(t)).alias(f"test_set_{i + 1}") for i, t in enumerate(test_sets)])

    # ---- checks and report
    assert assignment.get_column(key).n_unique() == assignment.height == len(all_mothers), "a mother is in more than one group"
    print(f"Mothers in total: {len(all_mothers):,}")
    print(f"  test set 1 (test hospitals, scans from {recent_from_year}): {len(hospital_recent):,}")
    print(f"  test set 2 (test hospitals, all years, incl. test set 1): {len(hospital_all):,}")
    print(f"  mothers left for the random test sets: {len(remaining):,}")
    for i, (fraction, r) in enumerate(zip(fractions, random_sets)):
        print(f"  test set {i + 3} (random {fraction:.0%} of those {len(remaining):,}): {len(r):,}")
    print(f"  test set {len(test_sets)} (unknown hospitals: an image whose institution is empty, not in the mapping "
          f"or has site: null): {len(unknown_mothers):,}")
    unknown_images = per_institution.filter(is_unknown).sort("images", descending=True)
    logging.info(f"Unknown institutions ({unknown_images.height}, largest first):\n{unknown_images.head(30)}")
    print(f"  train: {len(train):,}")
    return assignment
