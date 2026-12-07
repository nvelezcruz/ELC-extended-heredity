"""Read and write simulation settings and seeds."""

import csv


def read_seeds(path):
    with path.open(newline="") as stream:
        return [int(row["seed"]) for row in csv.DictReader(stream)]


def write_seeds(path, seeds):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed"])
        writer.writerows((seed,) for seed in seeds)


def read_settings(path):
    with path.open(newline="") as stream:
        return {row["setting"]: row["value"] for row in csv.DictReader(stream)}


def write_settings(path, settings):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["setting", "value"])
        writer.writerows(settings.items())


def simulator_settings(config):
    values = {
        "n_lineages": config.n_lineages,
        "n_generations": config.n_generations,
        "source_generation_start": config.source_tau_start,
        "source_generation_stop": config.source_tau_stop,
        "history_order": config.history_order,
    }
    values.update(config.parameter_overrides)
    return {name: str(value) for name, value in values.items()}
