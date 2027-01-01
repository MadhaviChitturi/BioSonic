import pandas as pd
import pytest

from biosonic.data import load_config, resolve_path
from biosonic.taxonomy import map_labels


def test_statuses_and_no_label_lost():
    official = pd.DataFrame(
        [("aaa", "species", "A Thrush", "Turdus a", "P", "Turdidae (Thrushes)"),
         ("bbb", "species", "B Warbler", "Setophaga b", "P", "Parulidae (New World Warblers)"),
         ("ccc", "slash", "C/D Sparrow", "Spizella c/d", "P", "Passerellidae (Sparrows)")],
        columns=["species_code", "category", "primary_com_name", "sci_name", "order1", "family"])
    older = pd.DataFrame({"code": ["old", "gone"], "sci_name": ["Setophaga b", "Lost l"]})
    labels = ["aaa", "old", "ccc", "gone", "never"]
    table = map_labels(labels, official, older, "test")
    assert table.original_label.tolist() == labels
    assert table.status.tolist() == ["mapped", "changed code", "ambiguous", "unmapped", "unmapped"]
    assert table.group.tolist() == ["thrush", "warbler", "sparrow", "", ""]
    assert table.mapped_code.tolist()[1] == "bbb"
    assert table.common_name.tolist()[3:] == ["", ""]


def test_saved_mapping_covers_the_model():
    path = resolve_path(load_config()["paths"]["outputs_dir"]) / "taxonomy" / "taxonomy_mapping.csv"
    if not path.exists():
        pytest.skip("run scripts/07_taxonomy.py first")
    table = pd.read_csv(path, keep_default_na=False)
    assert len(table) == 9736 and table.original_label.is_unique
    known = table.set_index("original_label")
    for code, name, group in [("norcar", "Northern Cardinal", "other"),
                              ("amerob", "American Robin", "thrush"),
                              ("swathr", "Swainson's Thrush", "thrush"),
                              ("whtspa", "White-throated Sparrow", "sparrow"),
                              ("comyel", "Common Yellowthroat", "warbler")]:
        assert known.common_name[code] == name and known.group[code] == group
