# LoCoMo evolution pilot

Run from the repository root on `data/locomo10-evo-v1` with Python 3.10+ and
`requests`. The frozen reference is `v1.5-freeze`. Every experimental stage
uses the pilot conversation only. The inventory reads metadata from the
official ten-conversation source. The default source path is
`../memory-evolution/external/locomo/data/locomo10.json`; override with
`LOCOMO_SOURCE` for a different installation of that same file.

```bash
python -m unittest discover -s benchmark_builder -p 'test_*.py' -v
python -B benchmark_builder/run_pilot.py
git diff --exit-code v1.5-freeze -- dual_axis_mem/ locomo3_minidev_v3.json
```

The remote generator, semantic reviewer and rubric judge use the existing
GPT6Luna interface. Set `OPENROUTER_API_KEY` or `MINIDEV_JUDGE_KEY_FILE` and,
if necessary, `LOCOMO_JUDGE_PROXY`. The two local Qwen3-8B endpoints use
ports 18200 and 18201. Inputs are keyed by SHA-256 of the complete inference
request. The private cache includes failed completions for usage accounting.
Generation uses the event/observation index and neighborhoods of selected
original turns. The reviewed pilot briefs are editorial inputs following the
first mining pass; synthetic additions are allowed only at documented stages.
The original QA fields and turns are preserved verbatim.

The release gate requires structural checks, an independent semantic review
against subsequent event summaries, and zero correct no-memory predictions
under both v3 reader templates using the v3 locked grading policy. The only
extra input to either empty template is the explicit checkpoint. A failed question
reopens its case, including the paired question and grading criteria. The dataset
hash is computed from the serialized data file. The pilot has separate review
packets and private keys. The full-set exporter accepts a merged dataset of
sufficient size, samples 10 cases per type for 50 cases, and exports 25
same-speaker matched injected/original pairs for a 50-turn blinded exercise.
The pilot never invokes full-set export or advances to another conversation.

Private outputs live under `benchmark_builder/pilot/`; cached request receipts
are in `benchmark_builder/cache/`. Keep both for exact replay. Automated rubric
agreement and style checks do not establish human inter-annotator agreement.

Once the pilot exits successfully, run `python benchmark_builder/qc_pipeline.py`
to verify the locked dataset and audit receipts without network requests, and
`python benchmark_builder/report.py` to render all original/inserted evidence,
QA and grading criteria in `pilot/casebook.md`. To reproduce the pilot with
cache misses forbidden, set `LOCOMO_CACHE_ONLY=1`. The private cache is scoped
to this pilot; budget accounting includes all available provider usage receipts
(including unsuccessful completions and discarded drafts). The data branch
also provides an optional `compatibility.py` smoke test using the frozen v1.5
Python environment. It checks the raw pilot directly against v1.5's metric groups. Each QA carries the native scorer label in `sub_type` and the construction label in `diagnostic_subtype`. Newly injected IDs consist of the immediately preceding original ID and a per-anchor suffix.

Run the local refresh with `python benchmark_builder/run_pilot.py --preserve-from benchmark_builder/pilot/before_local_refresh/pilot.json`. The reviewed case drafts are versionable editorial inputs. This check holds the six approved cases fixed while rerunning all gates.

## Full release

Phase 2 pins the accepted Pilot file by SHA-256. The six new samples use the
mining and case-generation code in `phase2.py`, with whole-conversation
integration and resume checkpoints in `assemble.py`. `upgrade_dev.py` migrates
v3 IDs and native scoring labels, and `repair_dev.py` retains the v3 lineage.
Rejected drafts, targeted editorial patches, and original and adjudicated
verdicts are kept under `tmp/phase2`. Cloud and local receipts use a separate
`cache/phase2` namespace. `native_screen.py` independently checks native
ripple shortfalls for the six new conversations.

Run `merge_release.py` in the frozen algorithm environment after acceptance.
It checks each question/template, calendar cut, evidence mask, and per-case
semantic receipt. It reads the combined file using the four input adapters and
exports the locked dataset, rubrics, QC manifest and legacy change mapping.
The IAA packet supplies all original and injected turns through the last
checkpoint of its case. Respect each question's own earlier cutoff.
The naturalness packet contains 50 matched pairs of exactly equal word length;
the separate key is for the study coordinator.
