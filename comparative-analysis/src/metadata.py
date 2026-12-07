"""Write settings and runtime details as CSV."""

import csv


def write_metadata(path, settings):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["setting", "index", "value"])
        for name, value in settings.items():
            if isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        writer.writerow([name, item[0], item[1]])
                    else:
                        writer.writerow([name, index, item])
            else:
                writer.writerow([name, "", value])
