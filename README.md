# delegate-oversight-mimic

Preregistered protocol and code for a study of how well a physician, untrained language models and fine-tuned language models detect the errors of a language-model delegate that abstracts treatments from discharge summaries.

**Release 0.1.0 is the preregistration.** The protocol is `protocol/Paper30_protocol_v0.1.0.docx`. It was released before any checker was trained or run on the test cohort. Cite the Zenodo DOI of version 0.1.0 as the registration.

**This repository contains no MIMIC data**: no note text, no patient, admission or note identifiers.

## Contents

| Path | Content |
|---|---|
| `protocol/` | The protocol, with the pilot's go/no-go rule |
| `scripts/00_lock/lock_note_lists_v2.py` | Draws the reading set, the shared subset and the training set once |
| `locks/locked_lists.json` | Counts and SHA-256 hashes of the drawn lists |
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

Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Scripts declare their dependencies inline (PEP 723).

    uv run --python 3.12 scripts/00_lock/lock_note_lists_v2.py

## Licence

Code: MIT (see `LICENSE`). Protocol, counts and hashes: CC BY 4.0.
