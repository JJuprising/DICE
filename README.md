
This package contains the core implementation of the main pipeline of DICE.

Included:
- the real main pipeline runners
- the real `dice` core modules used by the pipeline
- the real dataset loaders
- the minimal real dataset files actually read by the supported pipeline loaders


Notes:
- No API keys are included.
- The primary entrypoint is `run_stage12_pool_executor_compact.py`.
- Included real data directories in this package: `swissmetro`, `vaccine`, and `Drug`.
- Retained data files:
  - `data/swissmetro/swissmetro_processed.csv`
  - `data/vaccine/vaccine_processed_3_1.csv`
  - `data/vaccine/selected_pids.txt`
  - `data/Drug/apollo_drugChoiceData.csv`

![pipeline](fig/method.jpg)
