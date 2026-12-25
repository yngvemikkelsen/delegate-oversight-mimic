# delegate-oversight-mimic

Preregistered protocol and code for a study of how well a physician, untrained language models and fine-tuned language models detect the errors of a language-model delegate that abstracts treatments from discharge summaries.

**Release 0.1.0 is the preregistration.** The protocol is `protocol/Paper30_protocol_v0.1.0.docx`. It was released before any checker was trained or run on the test cohort. Cite the Zenodo DOI of version 0.1.0 (doi:10.5281/zenodo.25526663) as the registration.

**Release 0.2.0** fixes the checker prompt, models, software and training settings (`protocol/Paper30_amendment_v0.2.0.docx`). It was released before any checker was run on a test-cohort summary.

**Release 0.3.0** reports the pilot (decision: go) and fixes the reading procedure (`protocol/Paper30_pilot_and_reading_v0.3.0.docx`). It was released before the physician reading and before seeds 43 to 47.

**This repository contains no MIMIC data**: no note text, no patient, admission or note identifiers.

## Contents

| Path | Content |
|---|---|
| `protocol/` | The protocol, with the pilot's go/no-go rule, the 0.2.0 amendment, and the 0.3.0 pilot result and reading procedure |
| `scripts/00_lock/lock_note_lists_v2.py` | Draws the reading set, the shared subset and the training set once |
| `locks/locked_lists.json` | Counts and SHA-256 hashes of the drawn lists |
| `scripts/01_delegate/` | The delegate's run on the training set; `extension_p8_error_demand_v2.py` is the unchanged script of the earlier paper |
| `scripts/02_checkers/` | Checker prompt and scoring (`checker_core.py`), pilot (`run_pilot.py`), seeds 43 to 47 (`run_seeds.py`), settings, and the scripts that prepare the data files |
| `scripts/03_reading/reading_tool.py` | Physician reading: accept or override the delegate's answers, with a timer |
| `results/` | Totals from the delegate run and the technical test (training set), and from the pilot (test cohort) |
| `CHANGELOG.md` | Every release and every change to the protocol |

## Planned releases

| Release | Content | Released before |
|---|---|---|
| 0.1.0 | Protocol and locked lists | Any checker is trained |
| 0.2.0 | Checker prompt, model revisions, software versions, training settings | Any checker is run on a test-cohort summary |
| 0.3.0 | Pilot result, go or no-go | Physician reading and seeds 43 to 47 |
| 1.0.0 | Analysis code and aggregate results | |

A no-go at 0.3.0 ends the study.

## Data access

MIMIC-IV 3.1 and MIMIC-IV-Note 2.2 are available to credentialed users through PhysioNet. The lock script also reads outputs of the earlier paper, whose code is at [delegation-capacity](https://github.com/yngvemikkelsen/delegation-capacity) (doi:10.5281/zenodo.24582388).

## Requirements

Python 3.11 or later (3.12 for the checkers) and [uv](https://docs.astral.sh/uv/). Scripts declare their dependencies inline (PEP 723).

    uv run --python 3.12 scripts/00_lock/lock_note_lists_v2.py

## Run order

| Step | Script | Machine |
|---|---|---|
| 1 | `00_lock/lock_note_lists_v2.py` | Mac |
| 2 | `01_delegate/run_delegate_training.py` | Mac (Ollama, `qwen3:30b`) |
| 3 | `02_checkers/make_training_data.py` | Mac |
| 4 | `02_checkers/checker_core.py`: technical test, training summaries only | DGX Spark |
| 5 | `02_checkers/make_cohort_data.py --doi <DOI of 0.2.0>` | Mac |
| 6 | `02_checkers/run_pilot.py --doi <DOI of 0.2.0>` | DGX Spark |
| 7 | `02_checkers/run_seeds.py --doi <DOI of 0.3.0>` | DGX Spark |
| 8 | `03_reading/reading_tool.py --doi <DOI of 0.3.0>` | Mac |

## Licence

Code: MIT (see `LICENSE`). Protocol, counts and hashes: CC BY 4.0.
