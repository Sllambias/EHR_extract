import logging
import numpy as np
import os
import polars as pl
import yaml
from datetime import datetime
from EHR_extract.extract import handle_standard_condition
from EHR_extract.utils.custom_find_functions import (
    find_images_with_predicted_classes,
    find_images_within_time_windows,
    match_images_with_child,
    match_value_with_child_cpr_on_birthdate,
)
from EHR_extract.utils.utils import load_table, merge_composed_population_tables, merge_population_tables, parse_date
from sklearn.model_selection import KFold

from EHR_extract.utils.custom_find_functions import find_pregnancies_with_required_views

custom_functions = {
    "find_images_within_time_windows": find_images_within_time_windows,
    "find_images_with_predicted_classes": find_images_with_predicted_classes,
    "find_pregnancies_with_required_views": find_pregnancies_with_required_views,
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
    cervix_images_within_timerange = img_population
    for custom_cfg in cfg.get("imaging_matching_criteria", {}):
        fn = custom_functions[custom_cfg.function]
        args = custom_cfg.args
        cervix_images_within_timerange, _ = fn(
            **args,
            population=cervix_images_within_timerange,
            population_key_column=cfg.population_key,
        )

    # Then get all parity 1 IDs
    for criterion in cfg.get("conditional_criteria", {}):
        criterion_population = set()
        for condition in criterion.conditions:
            if "standard" in condition.keys():
                table = handle_standard_condition(condition, population, "CPR_BARN", "CPR_BARN", False)
                matched_ids = set(table[condition.match_on])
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
    """Lower case with single spaces, so that spellings in the mapping and the image database match."""
    if name is None:
        return ""
    return " ".join(str(name).casefold().split())


def find_test_hospital_images(cfg, population):
    """All mothers, their images at one of cfg.test_hospitals.sites, and their images at unknown institutions."""
    population = merge_population_tables(cfg.tables, population=population, strict=False)
    images = merge_population_tables([cfg.imaging_table], population=pl.DataFrame(), strict=False)
    mothers = set(population[cfg.population_key].drop_nulls()) | set(images[cfg.population_key].drop_nulls())

    mapping_file = cfg.test_hospitals.mapping_file
    sites = list(cfg.test_hospitals.sites)
    with open(mapping_file, encoding="utf-8") as f:
        mapping = yaml.safe_load(f)
    site_of = {normalise_institution(name): entry["site"] for name, entry in mapping.items()}
    unknown_sites = set(sites) - set(site_of.values())
    if len(unknown_sites) > 0:
        raise ValueError(f"Sites not in {mapping_file}: {unknown_sites}")

    institutions = images.group_by("INSTITUTION_NAME").agg(IMAGES=pl.len()).sort("IMAGES", descending=True)
    institution_sites = [
        site_of.get(normalise_institution(name), "not in mapping") for name in institutions["INSTITUTION_NAME"]
    ]
    institutions = institutions.with_columns(SITE=pl.Series(institution_sites, dtype=pl.String))
    unknown_institutions = institutions.filter(pl.col("SITE").is_null() | (pl.col("SITE") == "not in mapping"))
    if len(unknown_institutions) > 0:
        with pl.Config(tbl_rows=-1):
            logging.warning(f"Institutions not in {mapping_file} or with site: null:\n{unknown_institutions}")
    test_institutions = institutions.filter(pl.col("SITE").is_in(sites))["INSTITUTION_NAME"]
    if len(test_institutions) == 0:
        raise ValueError(f"No institution in the image database is at the sites {sites}")
    test_images = images.filter(pl.col("INSTITUTION_NAME").is_in(test_institutions.implode()))
    unknown_names = unknown_institutions["INSTITUTION_NAME"].implode()
    unknown_images = images.filter(pl.col("INSTITUTION_NAME").is_in(unknown_names, nulls_equal=True))
    return mothers, test_images, unknown_images


def test_hospitals(cfg, population):
    """Mothers with an image at a test hospital or in previous_test_split go to test, all other mothers to train."""
    mothers, test_images, _ = find_test_hospital_images(cfg, population)
    test_population = set(test_images[cfg.population_key].drop_nulls())
    if cfg.get("previous_test_split") is not None:
        test_population |= set(load_table(cfg.previous_test_split)[cfg.population_key].drop_nulls())
    train_population = mothers - test_population

    print(f"Made train split of len: {len(train_population)} and test split of len {len(test_population)}")
    train_df = pl.DataFrame({cfg.population_key: sorted(train_population)})
    test_df = pl.DataFrame({cfg.population_key: sorted(test_population)})
    return train_df, test_df


def hospital_and_random_test_sets(cfg, population):
    """One row per mother with her split and test_set_* columns: test hospitals, random, unknown hospitals or train."""
    key = cfg.population_key
    assert sum(cfg.random_test_sets) <= 1, f"random_test_sets add up to more than 1: {cfg.random_test_sets}"
    mothers, test_images, unknown_images = find_test_hospital_images(cfg, population)
    hospital_all = set(test_images[key].drop_nulls())
    recent_images = test_images.filter(parse_date("STUDY_DATE").dt.year() >= cfg.recent_from_year)
    hospital_recent = set(recent_images[key].drop_nulls())
    unknown_hospitals = set(unknown_images[key].drop_nulls()) - hospital_all

    remaining = sorted(mothers - hospital_all - unknown_hospitals)
    order = np.random.default_rng(seed=cfg.random_seed).permutation(len(remaining))
    random_sets = []
    start = 0
    for fraction in cfg.random_test_sets:
        size = int(len(remaining) * fraction)
        random_sets.append({remaining[i] for i in order[start : start + size]})
        start += size

    splits = {"test_hospitals_recent": hospital_recent, "test_hospitals_older": hospital_all - hospital_recent}
    for i, random_set in enumerate(random_sets):
        splits[f"test_random_{i + 1}"] = random_set
    splits["test_unknown_hospitals"] = unknown_hospitals
    splits["train"] = set(remaining).difference(*random_sets)
    rows = []
    for split, split_mothers in splits.items():
        rows += [(mother, split) for mother in sorted(split_mothers)]
    assignment = pl.DataFrame(rows, schema=[key, "split"], orient="row")
    for i, test_set in enumerate([hospital_recent, hospital_all, *random_sets, unknown_hospitals]):
        assignment = assignment.with_columns(pl.col(key).is_in(list(test_set)).alias(f"test_set_{i + 1}"))
    print(assignment["split"].value_counts(sort=True))
    return assignment
