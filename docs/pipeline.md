# Running the pipeline (Phase 9)

```powershell
.venv/Scripts/python.exe scripts/run_pipeline.py --demo
```

| Option | What it does |
|---|---|
| `--list` | Shows each step and whether its results exist |
| `--all` | Runs every step without results, in order |
| `--step NAME` | Runs one step |
| `--demo` | Detects and classifies 10 minutes (from 25,200 s) into `outputs/demo/` |
| `--force` | Runs finished steps again. Never retrains or rescores the test split |

- **"Finished" means the result files exist.** The pipeline does not notice that an earlier step or the config changed; use `--force` for the steps affected.
- **Needed before any run:** the recording (`paths.audio` in `configs/config.yaml`), the packages in `requirements.txt` and the AST weights in the Hugging Face cache. The demo also uses the trained detector in `models/`.
- **Made by hand, not by the pipeline:** the downloaded eBird files in `data/raw/`, the listening review (`scripts/05b_review_pack.py`) and its answers.
- The `regional` and `taxonomy` steps also read the taxonomy file inside `.venv-nighthawk/`.

## Final table

`outputs/final/unit01_integrated_results.csv`: one row per candidate. Columns are explained in `data_dictionary.csv`, checks are in `validation.json`.

- `predicted_label` comes from the regional view and is unverified. Empty names mean "uncertain".
- `review_status`: the listening review was made on an earlier candidate list (threshold 0.5), so clips are matched to candidates by time, not by ID. 22 of the 60 clips match a current candidate.
