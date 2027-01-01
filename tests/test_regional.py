import pandas as pd

from biosonic.regional import read_barchart, regional_species


def row(name, september):
    values = ["0.0"] * 48
    values[32:36] = [str(v) for v in september]
    return "\t".join([name, *values]) + "\t\n"


def test_september_is_weighted_and_only_real_species_kept(tmp_path):
    sizes = ["1.0"] * 48
    sizes[32] = "3.0"
    path = tmp_path / "bar.txt"
    path.write_text("Sample Size:\t" + "\t".join(sizes) + "\n" + row("Veery", [0.6, 0, 0, 0])
                    + row("teal sp.", [1, 1, 1, 1]) + row("Rare Bird", [0.0001, 0, 0, 0])
                    + row("Unknown Name", [1, 1, 1, 1]), encoding="utf-8")
    frequency = read_barchart(path, 9)
    assert frequency["Veery"] == 0.6 * 3 / 6
    taxonomy = pd.DataFrame({"name": ["Veery"], "code": ["veery"],
                             "family": ["Turdidae (Thrushes and Allies)"]})
    table, unmatched = regional_species(frequency, taxonomy, 0.001)
    assert table.code.tolist() == ["veery"] and table.group.tolist() == ["thrush"]
    assert unmatched == ["Unknown Name"]
