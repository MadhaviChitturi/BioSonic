"""Map model labels (eBird species codes) to eBird/Clements names. Nothing is guessed."""

import pandas as pd

from biosonic.regional import GROUPS

# Entries of these categories stand for more than one species
NOT_ONE_SPECIES = {"slash", "spuh", "hybrid"}
COLUMNS = ["original_label", "status", "mapped_code", "common_name", "scientific_name",
           "family", "order", "category", "group", "taxonomy_version", "note"]


def map_labels(labels, taxonomy, older, version):
    """One row per label, in the same order.

    taxonomy: the official eBird file (species_code, category, primary_com_name, sci_name,
    order1, family). older: an earlier copy (code, sci_name), used only to follow a code that
    is gone to the entry with exactly the same scientific name."""
    by_code = taxonomy.set_index("species_code")
    old_names = older.drop_duplicates("code").set_index("code").sci_name
    rows = []
    for label in labels:
        row = {"original_label": label, "status": "unmapped", "taxonomy_version": version}
        code, note = None, ""
        if label in by_code.index:
            code = label
            row["status"] = "mapped"
        elif label in old_names.index:
            old = old_names[label]
            matches = taxonomy.species_code[taxonomy.sci_name == old].tolist()
            if len(matches) == 1:
                code = matches[0]
                row["status"] = "changed code"
                note = f"matched by scientific name {old}"
            elif matches:
                row["status"] = "ambiguous"
                note = f"{old} matches several entries: {' '.join(matches)}"
            else:
                note = f"code gone; earlier name {old} is not in this version"
        else:
            note = "code is in neither taxonomy file"
        if code is not None:
            entry = by_code.loc[code]
            family = entry.family.split(" (")[0] if isinstance(entry.family, str) else ""
            row.update(mapped_code=code, common_name=entry.primary_com_name,
                       scientific_name=entry.sci_name, family=family, order=entry.order1,
                       category=entry.category,
                       group=GROUPS.get(family, "other") if family else "")
            if entry.category in NOT_ONE_SPECIES:
                row["status"] = "ambiguous"
                note = f"{entry.category} entry, not one species"
        row["note"] = note
        rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS).fillna("")
