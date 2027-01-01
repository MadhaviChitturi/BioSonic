"""Species expected locally, from an eBird bar chart, and the views limited to them."""

import pandas as pd

GROUPS = {"Turdidae": "thrush", "Parulidae": "warbler", "Passerellidae": "sparrow"}


def read_barchart(path, month):
    """{species name: share of checklists in the month}. The file has four periods per
    month; they are weighted by their number of checklists."""
    first = 4 * (month - 1)
    sizes, frequency = None, {}
    for line in open(path, encoding="utf-8"):
        cells = line.rstrip("\n").split("\t")
        if cells[0] == "Sample Size:":
            sizes = [float(v) for v in cells[1 + first:5 + first]]
        elif sizes and len(cells) > 48:
            values = [float(v) for v in cells[1 + first:5 + first]]
            frequency[cells[0].split(" (<em")[0].strip()] = (
                sum(v * n for v, n in zip(values, sizes)) / sum(sizes))
    if not frequency:
        raise ValueError(f"No species rows found in {path}")
    return frequency


def is_species(name):
    """False for eBird entries that are not one species."""
    return not (" sp." in name or "/" in name or " x " in name or "(hybrid)" in name
                or "(Domestic" in name)


def regional_species(frequency, taxonomy, minimum, older_names=None):
    """(table of expected species with eBird codes, names that could not be matched).
    Names are matched exactly, or through the listed older name; nothing is guessed."""
    by_name = taxonomy.drop_duplicates("name").set_index("name")
    rows, unmatched = [], []
    for name, share in sorted(frequency.items(), key=lambda item: -item[1]):
        if share < minimum or not is_species(name):
            continue
        lookup = name if name in by_name.index else (older_names or {}).get(name)
        if lookup not in by_name.index:
            unmatched.append(name)
            continue
        entry = by_name.loc[lookup]
        rows.append({"code": entry.code, "name": name, "family": entry.family.split(" (")[0],
                     "september_frequency": share})
    table = pd.DataFrame(rows, columns=["code", "name", "family", "september_frequency"])
    table["group"] = table.family.map(GROUPS).fillna("other")
    return table, unmatched
