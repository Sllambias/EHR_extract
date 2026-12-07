import hydra
import logging
import numpy as np
import os
import polars as pl
from datetime import datetime
from dotenv import load_dotenv
from EHR_extract.utils.custom_split_functions import (
    hospital_and_random_test_sets,
    kfold,
    preterm_custom1,
    test_hospitals,
)
from EHR_extract.utils.paths import get_config_path
from EHR_extract.utils.utils import RecursiveSearchpathPlugin, merge_population_tables
from hydra.core.plugins import Plugins
from omegaconf import DictConfig

Plugins.instance().register(RecursiveSearchpathPlugin)

load_dotenv()

custom_split_functions = {
    "preterm_custom1": preterm_custom1,
    "kfold": kfold,
    "test_hospitals": test_hospitals,
    "hospital_and_random_test_sets": hospital_and_random_test_sets,
}


def create_splits(
    population_cfg,
    update_train_split: bool = False,
    update_test_split: bool = False,
    update_splits_negative: dict = False,
    holdout_frac=None,
    seed=None,
    custom_split_fn: str = None,
):
    population = pl.DataFrame()
    rng = np.random.default_rng(seed=seed)

    if custom_split_fn is not None:
        return custom_split_functions[custom_split_fn](population_cfg, population=population)

    if update_splits_negative:
        prev_train_population = set(pl.read_csv(update_splits_negative["train_split"])[population_cfg.population_key])
        prev_test_population = set(pl.read_csv(update_splits_negative["test_split"])[population_cfg.population_key])
        if update_splits_negative["update_train_split_negative"]:
            prev_train_population.difference_update(
                set(
                    pl.read_csv(update_splits_negative.update_train_split_negative)[
                        update_splits_negative.negative_population_key
                    ]
                )
            )

        if update_splits_negative["update_test_split_negative"]:
            prev_test_population.difference_update(
                set(
                    pl.read_csv(update_splits_negative.update_test_split_negative)[
                        update_splits_negative.negative_population_key
                    ]
                )
            )

        train_df = pl.DataFrame({population_cfg.population_key: list(prev_train_population)})
        test_df = pl.DataFrame({population_cfg.population_key: list(prev_test_population)})

        return train_df, test_df

    full_population = merge_population_tables(population_cfg.tables, population=population, strict=False)
    full_population = set(full_population[population_cfg.population_key])

    if update_train_split or update_test_split:
        prev_train_population = pl.read_csv(update_train_split)
        prev_test_population = pl.read_csv(update_test_split)

        full_population.difference_update(set(prev_train_population[population_cfg.population_key]))
        full_population.difference_update(set(prev_test_population[population_cfg.population_key]))
        if len(full_population) == 0:
            logging.warning("NO NEW SAMPLES IN UPDATE")

    n_unique_ids = len(full_population)
    holdout_size = int(n_unique_ids * holdout_frac)

    test_population = set(rng.choice(sorted(full_population), size=holdout_size, replace=False))
    train_population = full_population
    train_population.difference_update(test_population)

    print(f"Made train split of len: {len(train_population)} and test split of len {len(test_population)}")
    assert len(test_population & train_population) == 0, "polution between train & test"

    train_df = pl.DataFrame({population_cfg.population_key: list(train_population)})
    test_df = pl.DataFrame({population_cfg.population_key: list(test_population)})

    if update_train_split or update_test_split:
        train_df = train_df.vstack(prev_train_population)
        test_df = test_df.vstack(prev_test_population)

    return train_df, test_df


@hydra.main(
    config_path=get_config_path(),
    config_name="split_V3",
    version_base="1.2",
)
def main(cfg: DictConfig) -> None:
    splits = create_splits(
        population_cfg=cfg.population,
        update_train_split=cfg.get("update_train_split", False),
        update_test_split=cfg.get("update_test_split", False),
        update_splits_negative=cfg.get("update_splits_negative", False),
        holdout_frac=cfg.holdout_frac,
        seed=cfg.seed,
        custom_split_fn=cfg.get("custom_split_fn", None),
    )

    timestamp = datetime.today().strftime("%Y-%m-%d")

    # a split function that returns ONE table (one row per individual with its "split" group and test-set columns)
    # is written as a single split assignment file, to be used with paths.split_assignment_csv in extract.py
    if isinstance(splits, pl.DataFrame):
        assignment_path = os.path.join(cfg.paths.output_dir, f"split_assignment_{timestamp}.csv")
        if os.path.exists(assignment_path):
            logging.warning(
                "A SPLIT ASSIGNMENT WITH AN IDENTICAL NAME ALREADY EXISTS. WILL NOT SAVE THE CURRENTLY GENERATED SPLIT."
                "If this is intended manually delete the old split or change the output_dir."
            )
        else:
            os.makedirs(cfg.paths.output_dir, exist_ok=True)
            splits.write_csv(assignment_path, separator=",")
            print(f"Written: {assignment_path}")
        return
    train_df, test_df = splits

    train_output_path = os.path.join(cfg.paths.output_dir, f"train_split_{cfg.holdout_frac}_{timestamp}.csv")
    test_output_path = os.path.join(cfg.paths.output_dir, f"test_split_{cfg.holdout_frac}_{timestamp}.csv")

    if os.path.exists(train_output_path) or os.path.exists(test_output_path):
        logging.warning(
            "SPLITS WITH IDENTICAL NAMES ALREADY EXIST. WILL NOT SAVE THE CURRENTLY GENERATED SPLITS."
            "If this is intended manually delete the old splits or change the name/version of the current."
        )
    else:
        train_df.write_csv(train_output_path, separator=",")
        test_df.write_csv(test_output_path, separator=",")


if __name__ == "__main__":
    main()
