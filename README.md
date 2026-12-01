# TIDE 2.0

A data de-identification and anonymization toolkit that combines multiple anonymization strategies with cryptographic techniques and machine learning-based entity recognition.

## Get Started

### Dev Container (recommended)

The repository includes a [Dev Container](https://containers.dev/) configuration that sets up
the development environment automatically: Python 3.12, `uv`, all dependencies (including the
`llm` extra and the `dev` group), pre-commit hooks. It does not pass a GPU through to the container;
GPU-dependent tests need a host with CUDA.

**Prerequisites:**
- [Docker](https://docs.docker.com/get-docker/)
- [VS Code](https://code.visualstudio.com/) with the [Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers)

**Steps:**

1. Clone the repository and open it in VS Code:
   ```bash
   git clone https://github.com/susom/tide2-core.git
   cd tide2
   ```
2. When VS Code detects `.devcontainer/devcontainer.json`, click **Reopen in Container**
   (or run the command **Dev Containers: Reopen in Container** from the command palette).
3. The virtual environment at `.venv` in the workspace is activated by default in all terminals.

The Dev Container includes these VS Code extensions pre-installed: Python, ty, Ruff, Jupyter,
and TOML support.

### Local Installation (without Dev Container)

If you prefer to develop outside the Dev Container:

```bash
# Install uv (https://docs.astral.sh/uv/getting-started/installation/)
# macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install
git clone https://github.com/susom/tide2.git
cd tide2

uv python install 3.12.8
uv sync

# Activate the virtual environment before running any Python commands
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows (PowerShell)
```

### Quick Start: Interactive Tutorial

The tutorial notebook walks you through the de-identification pipeline step by step.

**In the Dev Container (or local VS Code):**

1. Open `notebooks/tide2_pipeline.ipynb` (the Jupyter extension is pre-installed in the Dev Container)
2. When prompted for a kernel, select the `.venv (Python 3.12)` environment

**Jupyter in the browser (local installation):**

```bash
uv sync --group dev              # Install Jupyter (dev dependency group)
source .venv/bin/activate
jupyter notebook notebooks/tide2_pipeline.ipynb
```

View the notebook on GitHub: [TIDE 2.0 Pipeline Tutorial](https://github.com/susom/tide2/blob/main/notebooks/tide2_pipeline.ipynb)

**Troubleshooting:**
- **Run from the repo root** — launch Jupyter from the `tide2/` directory so that relative paths resolve correctly.
- **GCP credentials are not required** — the notebook downloads the transformer model from HuggingFace Hub by default. Set `project_id` and `bucket_name` in the Configuration cell only if you want to use GCS-hosted weights.
- **Kernel crashes** — if the Jupyter kernel crashes repeatedly, restart Jupyter (`Ctrl+C`, then re-launch) and run the cells from the top.

### Visualizer Preview

TIDE 2.0 includes a Streamlit visualizer for comparing original and de-identified text side by side:

![TIDE 2.0 Visualizer](notebooks/images/visualizer_screenshot.png)

Launch it with:
```bash
# Point directly to a pipeline output directory or single Parquet file
tide2-visualizer ./data/output

# Or launch with blank interface
tide2-visualizer
```

To stop the visualizer, press `Ctrl+C` in the terminal (works on macOS, Linux, and Windows).

---

## Overview

TIDE 2.0 is a Python package for anonymizing sensitive data in healthcare and research contexts. It identifies and anonymizes personally identifiable information (PII) while maintaining data utility for analysis and research.

## Features

### Entity Recognition
- **Transformer-based NER**: HuggingFace transformer models with direct batch inference (bypasses HF pipeline), token-accurate windowing of whole notes, and per-note BIO aggregation to document-level entities
- **Regex recognizers**: Phone, URL/IP, Email, SSN, Address — replacements for Presidio defaults (10-100x faster)
- **Healthcare-specific**: MRN, Accession Number, HAR code recognizers
- **Known values detection**: Aho-Corasick based matching against patient databases
- **Specialized**: Base64 image detection, genetic sequence detection, LLM-based JSON recognizer
- **Cached results**: Pre-computed NER results from GPU batch processing via `CachedResultsTransformerRecognizer`
- **Presidio Integration**: Built on Microsoft's Presidio framework

### Anonymization Strategies
- **HIPS (Healthcare Identity Protection System)**: Cryptographic deterministic anonymization for names, locations, and alphanumeric identifiers
- **Faker Integration**: Realistic fake data generation
- **Date Jittering**: Deterministic, privacy-preserving date shifts derived from patient keys
- **Age Grouping**: Age range categorization
- **ZIP code Safe Harbor**: HIPAA Safe Harbor ZIP reduction (3-digit prefix, or `000` for small areas) from 2020 Census populations, for ZIP entities and the ZIP inside addresses; see [ZIP code anonymization](#zip-code-anonymization-hipaa-safe-harbor)
- **Free-text operators** (opt-in with `--text-operators TYPE=METHOD,...`): in free text, choose a method for
  each entity type. Every other type keeps its default anonymization. Methods:
  - `keep`: leave the type as it is, for example `--text-operators DATE=keep,DATE_TIME=keep,AGE=keep`.
    `DATE_TIME` is listed on its own. Kept text is real PHI in the output. The recognizers still find every type,
    and kept spans appear in `anonymizer_results_json` with operator `keep`.
  - `hash` (the ID types `MRN`, `HAR`, `ACC_NUM`, `ID`, `CSN_ID`, `US_SSN`, `PHONE_NUMBER`, `PHONE`,
    `MEDICAL_LICENSE`): replace the value with `HMAC-SHA256(key, salt | value)` instead of FPE, for example
    `--text-operators MRN=hash,CSN_ID=hash`. The output is 64 uppercase hex characters and cannot be reversed. The
    same value, `salt` and `key` give the same hash in every table and note of a run. Case and outer spaces of the
    value do not matter. `fpe_mode` has no effect on a hashed type. A cell uses it with `method="hash"`.
  - `acc_num_hash` (`ACC_NUM` only): SHA256-based, compatible with BigQuery UDF; needs `--acc-num-salt` and
    `--acc-num-study-id`. Without it, accession numbers use HIPS alphanumeric encryption like MRN and HAR.

  `text_operators` applies to notes and `FREE_TEXT` cells only. A structured cell has one entity type, so the
  caller chooses its method: the `method` argument of `anonymize_cell` (`None` for the default, or
  `"hash"`, or `"acc_num_hash"`). `keep` is not a cell method: to keep a column, do not send it to anonymization.
- **Policy** (`AnonymizationPolicy`, `tide2.anonymizers.cell`): one frozen, checked set of options that
  `AnonymizerWorker`, `create_anonymizer_actor`, `anonymize_free_text` and `anonymize_cell` take as `policy=`.
  Secrets (`salt`, `key`, `acc_num_salt`, `acc_num_study_id`) stay separate arguments (`--acc-num-salt`,
  `--acc-num-study-id`); `acc_num_hash` needs both. The same fields apply to notes, cells and
  `FREE_TEXT` cells, except `text_operators` (free text only):

  | Field | Default | CLI |
  |---|---|---|
  | `min_jitter_days`, `max_jitter_days` | 3, 180 | `--min-jitter-days`, `--max-jitter-days` |
  | `max_age` (1 to 150, or -1 for no age cap) | 90 | `--max-age` |
  | `text_operators` (free text only) | none | `--text-operators` |
  | `jitter_required` | off | `--jitter-required` |
  | `fpe_mode` | `strict` | `--fpe-mode` |
  | `zip_mode` | `relaxed` (when unset) | `--zip-mode` |
  | `transformer_score_threshold` | 0.0 | `--transformer-score-threshold` |
  | `recognizer_score_threshold` | 0.0 | `--recognizer-score-threshold` |

  The two score thresholds apply to the spans of notes and `FREE_TEXT` cells: a span with a score below the
  threshold of its recognizer type stays clear text. A span is a transformer span when its
  `recognition_metadata["recognizer_name"]` starts with `TransformersRecognizer` or is
  `CachedResultsTransformerRecognizer`; every other span (regex, known values, no metadata) uses
  `recognizer_score_threshold`. The recognizer stage still records every span. The default 0.0 anonymizes all of them.
  Overlaps are resolved once, in the anonymizer, after the thresholds.
  A below-threshold PHI span is real PHI in the output, as with `keep` in `text_operators`.

  ```python
  policy = AnonymizationPolicy(fpe_mode="relaxed", text_operators="DATE=keep")
  worker = AnonymizerWorker(salt, key, policy=policy)
  anonymize_cell(value, "MRN", salt, key, policy=policy)
  ```

### Cryptographic Protection
- **Format-Preserving Encryption (FPE)**: Maintains data format during encryption
- **Key Management**: Key generation, storage, and derivation utilities
- **Deterministic date jitter**: Batch-capable date shift derivation from cryptographic keys
- **String Selection**: HMAC-based cached string selection

#### Format-preserving encryption (FPE)

Identifier entity types (`MRN`, `HAR`, `ID`, `CSN_ID`, `US_SSN`, `PHONE_NUMBER`, `PHONE`, `MEDICAL_LICENSE`) are pseudonymized with **NIST FF1** (AES-256, via the `fastfpe` package). Non-alphanumeric characters stay where they are; the alphanumeric content is permuted inside its class and keeps its length. The mapping is one-to-one and reversible, has no length limit, and does not depend on the entity type or on whether the value is stored as `STRING` or `INT64`.

| Class | Content | Output |
|---|---|---|
| N | digits, no leading zero | digits, no leading zero (`int()` is safe; 19-digit values stay on the same side of 2^63-1) |
| Z | exactly `0` | `0` |
| S | digit string starting with `0` (two or more characters) | digit string starting with `0` |
| A | contains a letter | contains a letter |

Content shorter than FF1's minimum domain (fewer than 6 digits or 4 alphanumeric characters) is permuted with keyed tables built on first use; longer content uses FF1 with cycle-walking back into the same class. `FormatPreservingEncryption.encrypt_int` and `decrypt_int` apply the same mapping to `INT64` values. How collision-freeness is tested, and the results for `INT64`, are in the [FPE verification guide](guides/fpe_collision_free_verification.md).

FF1 replaces FF3, which NIST withdrew; FF3-1 is also removed in the second public draft of NIST SP 800-38G Rev. 1 (2025). **FPE pseudonyms are not compatible with releases that used FF3**, in notes and in tables. The two mappings share the same output values, so an old pseudonym can be equal to a new pseudonym of a different identifier. Do not mix or join outputs from before and after this change: such a join can link unrelated records. Re-run from source data to regenerate them.

##### Relaxed mode for `INT64` cells

`AnonymizationPolicy(fpe_mode="relaxed")` (strict is the default) pseudonymizes a cell that is an `INT64` with a keyed permutation of the `INT64` range instead of FF1: an 8-round Feistel network whose round function is FarmHash (`cityhash==0.4.10`, module `farmhash`), with the sign handled outside the permutation. Measured through `anonymize_cell` (Apple Silicon, Python 3.12), it takes about 2.7 µs per value against 10 to 12 µs for FF1. An `INT64` is a Python `int` or a string of digits in the `INT64` range with no leading zero and no `-0` (for example `123456` or `-5`). Anything else (leading zeros, separators, letters, values beyond `INT64`) still uses FF1.

- **No collisions:** distinct `INT64` values always get distinct outputs, whatever the number of values. A keyed hash cut to 63 bits would give a 5% chance of a collision at 10^9 distinct values and near certainty at 10^10.
- **Sign, but not zero:** a non-negative value stays non-negative and a negative one stays negative. Zero is not a fixed point: `0` maps to another value, and another value maps to `0`. Strict mode keeps `0` as `0`. Do not rely on `0` as a sentinel in relaxed mode.
- **The digit count changes.** About 89% of non-negative outputs have 19 digits. A column that must keep the length uses the default `fpe_mode="strict"`.
- **Cells and notes match only in one mode:** the same MRN gets a relaxed pseudonym in a cell and an FF1 pseudonym in a note when their policies differ. Use the same `fpe_mode` (`--fpe-mode` for the runner) for notes and cells when a pseudonymized `INT64` ID must link a table row to a note. A dataset must use one mode throughout, because the two modes give different outputs for the same value.
- **Notes and `FREE_TEXT` cells follow the policy:** both use `fpe_mode` like any other cell.
- **Security:** relaxed mode is keyed pseudonymization, not NIST-approved encryption. One-to-one output is guaranteed by the Feistel structure; secrecy rests on FarmHash, keyed with a 32-byte prefix, behaving like a keyed PRF, which has no proof. It protects against someone holding pseudonymized tables without the key. It does not cover an attacker with many known (input, output) pairs; use strict mode for that.

### Ray-based Batch Processing
- **Runner module**: Single-node job runner with local and VM modes via `tide2-runner` CLI
- **Ray actors**: `RecognizerActor`, `AnonymizerActor`, `TransformerInferenceActor`, `BIOAggregationActor` for `ray.data.map_batches`
- **Two-stage GPU/CPU pipeline**: whole notes flow to the GPU actor (tokenize → token-window → forward), which returns raw BIO tokens; the CPU aggregation actor turns them into document-level `recognizer_results_json` concurrently via Ray Data streaming. There is no separate char-chunking stage and no separate reassembly stage — the actor's token-windowing is the single chunker.
- **Single length authority**: the model's real tokenized context window (`MODEL_MAX_LENGTH`, pinned per model in `bert_transformer_configuration.json`) is the only sequence-length source. The per-window content-token budget is `MODEL_MAX_LENGTH` minus the tokenizer's special tokens; a model config missing `MODEL_MAX_LENGTH` fails fast rather than falling back to the tokenizer's unreliable sentinel.
- **Direct inference**: Bypasses HuggingFace pipeline dispatch loop with a single batch tokenize → GPU forward pass → offset-based extraction. Tokenization happens **exactly once** per batch (ragged, no truncation, with char offsets); windowing and OOM retries reuse that single tokenization and never re-tokenize.
- **Token-accurate windowing**: The GPU actor covers **every token of every note**. Any note that tokenizes past the per-window token budget is sliced into overlapping ≤-budget token windows instead of being truncated — the earlier char-approximation chunker (`1 token ≈ 4 chars`) plus truncation silently dropped the tail of token-dense notes (real clinical text runs ~2.2–3.2 chars/token, so a char-sized chunk can be well over 512 tokens and lose ~30% of its content), so PHI there was never detected or redacted. Because notes are windowed whole, char offsets are already document-relative; window predictions are merged back per note and overlap-region duplicates are removed by the aggregation stage (BIO raw-token tuples + span-level IoU).
- **GPU batching**: Windows are forwarded at an operator-supplied batch size (`--gpu-batch-size`), which should be set for real runs. Within a single `__call__` the windows are length-sorted so multi-slice batches don't pad short windows to the batch max. There is no auto batch sizing or memory model — size the forward for the load and rely on OOM recovery as the safety net.
- **OOM recovery**: On CUDA out-of-memory the GPU actor halves the batch and re-forwards the whole set over the **same** already-tokenized windows (never re-tokenizing) — a single owner of sub-batching. Recovery releases the failed forward's GPU tensors at the source so `empty_cache()` can actually reclaim between attempts and the retry converges instead of exhausting VRAM. The GPU allocator is also configured with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (via Ray `runtime_env`) as fragmentation headroom.
- **Fault tolerance**: Actor restarts, task retries, graceful shutdown
- **YAML config**: All CLI arguments can be specified in a YAML config file (`--config`)

### Utilities
- **Text processing**: Text chunking, BIO aggregation, span reconstruction, deduplication
- **String parsers**: Name parsing/classification, address parsing, format detection
- **Span metrics**: Gold vs ML evaluation, O(n log n) conflict resolution
- **GCS cache**: Auto-download models from GCS to `~/.cache/tide2/`

> **Note:** the batch inference pipeline runs **eager** (no `torch.compile`).
> Compilation was measured to add nothing at the batch sizes this pipeline runs,
> and its only wired mode (`reduce-overhead` / CUDA graphs) grew *reserved* VRAM
> per input shape and leaked toward OOM under shape churn, so it was removed. A
> stray `compiled_cache.bin` beside the model weights is ignored.

### Command Line Tools
- **`tide2-runner`**: Ray-based single-node job runner with five job types: `recognizer`, `anonymizer`, `transformer`, `pipeline` (full end-to-end), and `llm-recognizer`. Supports YAML config files (`--config`) and dry-run mode (`--dry-run` for recognizer, anonymizer, and llm-recognizer).
- **`tide2-visualizer`**: Streamlit app for side-by-side PHI comparison and inspection.


### Cloud Integration
- **GCS**: input/output I/O and model caching.
- **Automatic Caching**: Download and cache models from GCS automatically (`$TIDE_CACHE_DIR`).

## CLI Usage

### Runner CLI (Ray-based processing)

> **Input format note:** `run_pipeline` and `tide2-runner run pipeline` accept **Parquet input only** (a file path, directory, glob pattern, list of file paths, or `gs://` URI). Passing a `pandas.DataFrame` is no longer supported. If you have a DataFrame in memory, write it to Parquet first: `df.to_parquet("input.parquet")`. When `patient_id` is omitted or null, notes receive random date jitter (matching standalone anonymization) rather than a hash-derived shift.

```bash
# Run recognition locally
tide2-runner run recognizer -i ./data/input -o ./data/output

# Run with more resources (e.g. on a large VM), reading/writing from GCS
tide2-runner run recognizer -i gs://bucket/input -o gs://bucket/output \
    --num-cpus 224 --num-actors 200

# Run transformer NER on GPU (runs eager; the batch pipeline does not use torch.compile)
tide2-runner run transformer -i ./data/input -o ./data/transformer_output \
    --model StanfordAIMI/stanford-deidentifier-v2 --batch-size 2048

# Run transformer with YAML config
tide2-runner run transformer --config config.yaml

# Run the full pipeline (transformer -> recognizer -> anonymizer)
tide2-runner run pipeline -i ./data/input.parquet -o ./data/output \
    --model StanfordAIMI/stanford-deidentifier-v2

# Run discrete sequential stages with 32 blocks (optimized for 16-core, 1x L4 GPU):
tide2-runner run pipeline -i ./data/input.parquet -o ./data/output \
    --model StanfordAIMI/stanford-deidentifier-v2 --override-num-blocks 32

# If you are running on Mac, you can use --object-store-gb option to set
tide2-runner run pipeline -i ./data/input.parquet -o ./data/output \
     --model StanfordAIMI/stanford-deidentifier-v2  --object-store-gb 2

# Run anonymization
tide2-runner run anonymizer -i ./data/recognized -o ./data/anonymized \
    --salt /path/to/salt.bin --key /path/to/key.bin

# Run anonymization with strict HIPAA Safe Harbor ZIP codes (3-digit prefix, or 000 for small areas)
tide2-runner run anonymizer -i ./data/recognized -o ./data/anonymized \
    --salt /path/to/salt.bin --key /path/to/key.bin --zip-mode strict

# Run on a small box (e.g. 2-CPU Google Colab) WITHOUT deadlocking. Two fixes
# are required together (see below): fractional CPUs AND --no-checkpoint.
# GPU box (T4): the transformer actor is GPU-pinned, so budget read/write/agg
# fractionally; CPU-only box: also give the transformer actor ~C-1.
tide2-runner run pipeline -i ./data/input.parquet -o ./data/output \
    --model StanfordAIMI/stanford-deidentifier-v2 \
    --num-actors 1 --worker-num-cpus 1.5 \
    --read-cpus 0.25 --write-cpus 0.25 \
    --agg-num-cpus 0.5 --transformer-cpus 0.25 --no-checkpoint

# Inspect pipeline output interactively in the Streamlit visualizer
tide2-visualizer ./data/output
```

#### Execution modes: `discrete` (default) vs `streamed`

`tide2-runner run pipeline --execution-mode {discrete,streamed}` (and
`LocalJobRunner.run_pipeline(execution_mode=...)`) chooses how the three stages
are executed. **`discrete` is the default and the production mode; nothing about
it changed.**

The stages depend only on the LLM mode (`--llm-recognizer-mode`):

| Mode | Stages |
|---|---|
| `off` (default) | transformer, recognizer, anonymizer |
| `only` | LLM recognizer, anonymizer |
| `merge` | transformer, recognizer and LLM recognizer merged per note, anonymizer (discrete only) |

`run_pipeline` has no switch to skip a stage. To run some stages only, or to run
them on different machines, use the stage jobs. `tide2-runner run transformer`,
`recognizer`, `llm-recognizer` and `anonymizer` take the same settings as the
matching `run_pipeline` kwargs: `run_pipeline(transformer_kwargs=X)` does the same
as `LocalJobRunner.run_transformer(input_path, output_path, **X)`, except for the
hardware autotune (see below): `run_pipeline` fills every setting you left out and
logs the resolved table, and the stage jobs fill only the actor counts and the GPU
share. Each stage
reads the folder the previous stage wrote.

| | `discrete` (default) | `streamed` |
|---|---|---|
| Ray Data executions | one per stage | one for the whole pipeline |
| Stage boundary | Parquet on disk | blocks in the object store |
| GPU/CPU overlap | none (stages are sequential) | yes — the GPU stage overlaps the CPU stages |
| Files written | one folder per stage | `anonymizer_output` only |
| Row-level resume (`--no-checkpoint` off) | yes, every stage | final output only: a rerun into the same folder skips written rows but redoes every unfinished row through all stages |
| Multi-machine (stage 1 on a GPU box, 2/3 elsewhere) | yes — this is the point of the mode | no, refused |
| Nodes with ≤ 4 CPUs | supported (see below) | refused |
| `--llm-recognizer-mode merge` | yes | falls back to discrete |
| Return shape | per-stage manifests | `operator_stats` + row counts |

> **Merge mode limitation:** In `--llm-recognizer-mode merge`, discrete regex and
> LLM outputs are joined on `row_id` (`sha256(text_hash:patient_id)`). Input
> datasets must have unique `(text_hash, patient_id)` records. Repeated identical
> notes for the same patient will experience Cartesian join expansion; upstream
> deduplication or unique patient/note IDs are required. See
> [Running under an external orchestrator](#running-under-an-external-orchestrator).
>
> A rerun rebuilds `merged_recognizer_output` from `recognizer_output` and
> `llm_recognizer_output`: it deletes the merged folder and writes it again, so
> keep both recognizer folders until the run is finished. If one of them has no
> files, the merge stops with an error and deletes nothing.
>
> **Assigning unique row IDs before merge mode:**
> To prevent Cartesian join expansion in merge mode without dropping legitimate repeating notes, assign a unique `row_id` (such as a UUID) per source record:
> ```python
> import uuid
> import pyarrow as pa
> import pyarrow.parquet as pq
>
> table = pq.read_table("notes.parquet")
> # Assign a unique UUID per record so every row has a distinct join key:
> row_ids = [str(uuid.uuid4()) for _ in range(len(table))]
> table = table.append_column("row_id", pa.array(row_ids, type=pa.string()))
> pq.write_table(table, "prepared_notes.parquet")
> ```

Use `streamed` for development, benchmarks, and single-box batches, where one
cluster does all three stages. Stay on `discrete` for production, for anything
multi-machine, for long-running or unattended jobs (you want resume), and on
small boxes.

The stages **pipeline**; they do not fuse. Ray only fuses `TaskPool → TaskPool`
and `TaskPool → ActorPool`, and all three stages are actor pools, so they remain
three operators streaming concurrently with blocks crossing the object store.
The win is trading Parquet write+read for object-store transfer, plus overlap,
plus paying Ray Data execution setup once instead of three times.

Two consequences worth planning for:

- **CPU admission.** All three pools are resident at once, so their minimum
  reservations must fit on one node or nothing schedules. Streamed uses
  autoscaling pools (`min_size`/`max_size`) and checks the budget against the
  largest node *before* execution, raising a message that names the offending
  operators instead of hanging at `0/1`. The check is a heuristic; the
  execution-level no-progress guard is the real backstop.
- **Memory.** `note_text` stays in the object store across all three operators,
  so size `--object-store-gb` for it. If the object store overflows, Ray spills
  — in plaintext — to its local spill directory. That is the same clinical text
  already present on the host in memory, in the input Parquet, and (in discrete
  mode) in the stage folders (`transformer_output`, `recognizer_output`), so plan host disk accordingly and
  dispose of the host's storage under the same rules as the output directory.

```bash
# Chain the stages in one execution on a single box
tide2-runner run pipeline -i ./data/input.parquet -o ./data/output \
    --model StanfordAIMI/stanford-deidentifier-v2 --execution-mode streamed
```

#### Running under an external orchestrator

This section is for people who launch many tide2 workers from a scheduler
(Kubernetes, Airflow, a batch queue) and need a crashed worker to be relaunched
without reprocessing notes it already finished. It applies to `discrete` mode.

For comprehensive individual stage input/output contracts, GPU/CPU fleet orchestration,
and multi-machine shared filesystem walkthroughs, see the
[Large-Scale Distributed Pipeline Guide](guides/large_scale_pipeline.md).

With checkpointing on (the default), re-running a stage on the same output
location skips notes already written. The mechanism, and why the rules below
follow from it, is described in the `_configure_checkpoint` docstring in the
[API reference](#api-reference).

**The contract.** tide2 does the resuming; the orchestrator keeps these four
guarantees:

| # | Guarantee | Why |
|---|---|---|
| 1 | Shards are disjoint: no note is in two shards. | tide2 does not deduplicate across jobs. |
| 2 | Each shard has its own stable output location, reused by every retry. | The checkpoint lives next to the output (`<output>_ray_checkpoint`). A new location means a new start. |
| 3 | At most one live attempt per shard. Launch a replacement only after the previous attempt is dead. | Ray's startup cleanup deletes the pending checkpoints and output files of any job using the same location, and committed IDs are loaded once at start. |
| 4 | Retries use the same input, model, settings and keys. Change any of them and use a new `<run_id>`. | The checkpoint is keyed on `row_id` by default across all stages (override with `--id-column`), so it cannot tell that a note was processed with different settings. |

No manifest and no lock are required. A lock only guards against a duplicate
attempt, which guarantee 3 already rules out.

**Recommended layout.** One location per shard under a run:

```text
gs://bucket/<run_id>/<shard>/                       # outputs, salt.bin, key.bin
    transformer_output/  recognizer_output/  anonymizer_output/
gs://bucket/<run_id>/<shard>/<stage>_ray_checkpoint  # per-stage checkpoints
```

```bash
# One worker; the same command is used for every retry of this shard
tide2-runner run pipeline \
    -i gs://bucket/input/shard-0007.parquet \
    -o gs://bucket/run-2026-10/shard-0007 \
    --model StanfordAIMI/stanford-deidentifier-v2
```

Output locations may be a local path, a network mount (NFS, Filestore, gcsfuse;
the same path must be visible on every node), or a `gs://` URI. `--execution-mode
streamed` needs a local directory.

**What happens when something fails.**

| Event | Result | Action |
|---|---|---|
| Worker process crashes or is killed | Blocks in flight are discarded; committed blocks are kept. | Relaunch the same command. |
| A Ray task fails and is retried inside a live job | Handled by Ray; a block is committed once. | None. |
| Node is lost | Same as a crash. | Confirm the old attempt is dead, then relaunch the same command. |
| Relaunch after the shard completed | Reads the input, writes nothing. | None. |
| Two attempts live on one shard | One deletes the other's pending files; output can be lost or duplicated. | Prevent it (guarantee 3). |
| Model, settings or keys changed | Notes already written are skipped and keep the old result. | Use a new `<run_id>`. |

**`row_id`.** If the input has no `row_id`, tide2 derives it inside the read as
`sha256(text_hash:patient_id)` (`"None"` for a null, NaN or blank patient). It depends only on
the note and the patient, so it is identical on every run and machine, and no
extra copy of the input is written. Call `tide2.runner.local_runner.normalize_source_batch`
(or `add_row_id` if `text_hash` is already computed) upstream to produce the same value.
A row with a null `row_id` or a null `text_hash`
in a column you supplied gets the derived value for that row; the other rows keep
theirs.

When the derived value is used, tide2 logs a WARNING: notes with the same text
and `patient_id` share a `row_id`. On a first run each is processed. After an
interruption and resume, once one of them has been committed the others are
treated as already processed, even if their note IDs differ. **tide2 does not
deduplicate.** If notes can repeat, supply a unique `row_id` per source row in
your data preparation. If identical notes must land in the same shard, shard by a
hash of `row_id`.

**When duplicates happen.**

| Situation | Duplicate rows in the output? | Action |
|---|---|---|
| Checkpoint on, same output folder | No. | None. |
| Checkpoint off, same output folder | Yes. Ray appends to the folder. | Use a fresh output folder. |
| Two live runs on one output folder | Output can be lost or duplicated. | Prevent it (guarantee 3). |
| Repeated `(text_hash, patient_id)` and no unique `row_id` | No. On resume the repeats count as one row, so some are skipped. | Supply a unique `row_id`. |

**Do not**

- share an output or checkpoint location between live jobs;
- reuse a location after changing the model or keys;
- rely on tide2 to deduplicate.

**Cloud setup.** Every worker needs credentials for the bucket. `salt.bin` and
`key.bin` are written under the run's output location, so access to that
location also grants access to the key material. The `transformer_output` and `recognizer_output`
intermediates contain raw notes and need the same retention rules as the input.

#### Why small boxes deadlock (and how to size knobs by hardware)

This section is about **`discrete` mode**, which is fully supported on ≲4-CPU
boxes and always has been. `streamed` is refused there outright — do not try to
size these knobs for it.

Ray Data runs every operator of a stage concurrently and, under Ray 2.55's
reservation allocator, must reserve a minimum CPU slice for **every** eligible
operator at once. When that sum exceeds the cluster's CPUs, nothing schedules and
the stage hangs forever at `0/1` (`backpressured:tasks(ResourceBudget)`). On a
2-CPU box there are **two independent causes — both must be fixed together**:

1. **Whole-CPU operator reservations.** Defaults reserve ~1 CPU per operator;
   read + actor + agg + write exceeds 2. Fix with fractional CPUs.
2. **The checkpoint shuffle.** Row-level resume injects a sort + repartition
   shuffle (extra operators) that re-triggers the deadlock *even with* fractional
   CPUs. Fix with `--no-checkpoint` (trades resume capability, not correctness).

The knobs are additive and default to today's whole-CPU reservations + checkpointing
on, so omitting them preserves large-VM behavior. Size them to fit the sum of a
stage's *concurrent* operator reservations within the available CPUs (C = total CPUs):

- **Big box (C ≳ 16)**: use defaults (omit all knobs).
- **Transformer stage**: `--read-cpus`, `--write-cpus`,
  `--agg-num-cpus` (BIO aggregation actor), `--transformer-cpus` (CPU floor for the
  transformer actor; leave unset on GPU, set to ~`C - 1` on CPU-only boxes — it also
  caps the actor's torch threads).
- **Recognizer / anonymizer stages**: `--worker-num-cpus` (CPUs per actor),
  `--read-cpus`, `--write-cpus`. Do not confuse `--worker-num-cpus` with total cluster CPUs (`--num-cpus`).
- **All stages on C ≲ 4**: add `--no-checkpoint`.

On a machine with 4 CPUs or fewer the pipeline applies both fixes for you (the `tiny`
rule) — see *Hardware autotuning* below. The knobs above remain the way to override it.

### ZIP code anonymization (HIPAA Safe Harbor)

`--zip-mode` (anonymizer and pipeline jobs; also `zip_mode` in the YAML config) chooses how ZIP codes are reduced. There are two modes, `strict` and `relaxed`, and `relaxed` is the one used when the option is not given:

| Mode | Rule | Safe Harbor compliant |
|---|---|---|
| `strict` | The 3-digit prefix if all ZIPs sharing it have **more than 20,000** people, else `000` | Yes (45 CFR §164.514(b)(2)(i)(B)) |
| `relaxed` (used when `--zip-mode` is not given) | The full 5-digit ZIP if its 3-digit area has more than 20,000 people, else the real 3-digit prefix | **No**: use only under an expert determination or a data use agreement that allows 5-digit ZIPs. Pass `--zip-mode strict` for Safe Harbor |

| Input | `strict` | `relaxed` |
|---|---|---|
| `94305-1234` (large area) | `943` | `94305` (the +4 is always dropped) |
| `02139` (large area, leading zero) | `021` | `02139` |
| `03601` (area of 20,000 or fewer) | `000` | `036` |
| `2139`, `ABCDE` (not a 5-digit ZIP) | `[ZIP_CODE]` | `[ZIP_CODE]` |

A value that is not a 5-digit ZIP is masked and its note gets `processing_status` `failed` (see [When a note fails](#when-a-note-fails)); the other entities in the note are still anonymized.

- **Population data**: `src/tide2/resources/zip3_population_2020.tsv`, the 2020 Census total population of each ZIP Code Tabulation Area, summed by the first three digits (894 prefixes, 18 of them at or below 20,000). A prefix missing from the table counts as 0, so it is restricted. Rebuild it with `CENSUS_API_KEY=... uv run python scripts/zip/build_zip3_population.py` (free key at <https://api.census.gov/data/key_signup.html>); never commit the key.
- **Leading zeros**: ZIPs are handled as strings. `02139` keeps its zero and the restricted prefix is the string `000`. A 3- or 4-digit value is never zero-padded; it is masked. Store ZIP columns as strings: for the cell API (`anonymize_cell`) an integer ZIP is padded back to 5 digits and a warning is logged, but that cannot recover a ZIP that lost its zeros elsewhere.
- **Other labels**: the model labels `ZIP` and `ZIPCODE` use the same rule as `ZIP_CODE`.
- **ZIP inside an address**: in a detected full address (`LOCATION`, `HOSPITAL`, `VENDOR`) the ZIP follows the same mode, for example `123 Main Street, Cambridge, MA 02139` gives `<new street>, <new city>, MA 021` in strict mode and `MA 02139` in relaxed mode. A ZIP in an address that is not a 5-digit ZIP is replaced by `[ZIP_CODE]`, like a standalone one, and the note's `processing_status` is `failed` (see [When a note fails](#when-a-note-fails)); the rest of the address is still anonymized. The street, number and city are still replaced by `hips_location`; the state is kept.
- **Behavior change**: before `--zip-mode`, a `ZIP_CODE` entity was masked as `[ZIP_CODE]` and the ZIP inside an address was replaced by a random real ZIP. Both now follow the mode.
- **Python**: `anonymize_zip("02139", "strict")`, or `anonymize_cell(value, "ZIP_CODE", salt, key, policy=AnonymizationPolicy(zip_mode=...))` for a table cell (`zip_mode` defaults to `relaxed`).

### Standalone Stage Execution (Python API)

To run individual stages in Python across separate compute environments:

```python
from tide2.runner.local_runner import LocalJobRunner

runner = LocalJobRunner(num_gpus=1.0)

# Stage 1: Transformer inference
runner.run_transformer(
    input_path="shard_01.parquet",
    output_path="transformer_output",
    model_name="stanford-med-hdr/tide2-sentry-clinical-ner",
)

# Stage 2: Pattern and dictionary recognizer
runner.run_recognition(
    input_path="transformer_output",
    output_path="recognizer_output",
)

# Stage 3: Cryptographic anonymization
runner.run_anonymization(
    input_path="recognizer_output",
    output_path="anonymizer_output",
    salt_path="salt.bin",
    key_path="key.bin",
)
```

**Transformer Stage Parameters (`run_transformer`):**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `num_transformer_actors` | `int` | `None` | GPU actor count (auto-computed by hardware autotune). |
| `gpu_batch_size` | `int` | `None` | Token windows per GPU forward (actor halves and retries on OOM). |
| `batch_size` | `int` | `8` | Whole notes per actor call. |
| `chunk_overlap` | `int` | `None` | Token overlap between windows (default: from model config, e.g. 40). |
| `read_cpus` | `float` | `1.0` | CPUs reserved per `read_parquet` task. |
| `write_cpus` | `float` | `1.0` | CPUs reserved per `write_parquet` task. |
| `override_num_blocks` | `int` | `None` | Split input into explicit number of Ray Data blocks to prevent core starvation. |
| `enable_checkpoint` | `bool` | `True` | Row-level resume checkpointing (`<output>_ray_checkpoint`). Disable on $\le 4$ CPUs. |

**CPU Stage Parameters (`run_recognition` & `run_anonymization`):**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `num_actors` | `int` | `None` | Worker actor pool size (auto-detected via hardware autotune if unset). |
| `worker_num_cpus` | `float` | `1.0` | CPUs reserved per worker actor (lower to fit smaller machines). |
| `batch_size` | `int` | `150` / `200` | Batch size per worker actor (150 recognizer, 200 anonymizer). |
| `read_cpus` | `float` | `0.25` | CPUs reserved per `read_parquet` task. |
| `write_cpus` | `float` | `1.0` | CPUs reserved per `write_parquet` task. |
| `override_num_blocks` | `int` | `None` | Split input into explicit number of Ray Data blocks. |
| `enable_checkpoint` | `bool` | `True` | Row-level resume checkpointing (`<output>_ray_checkpoint`). Disable on $\le 4$ CPUs. |
| `dry_run` | `bool` | `False` | Validate schema and configuration without processing data. |

### Hardware autotuning

`tide2-runner run pipeline` (and `LocalJobRunner.run_pipeline`) read what this machine has —
CPUs, RAM, GPUs and GPU memory — and choose per-stage settings from the rules in
[`src/tide2/resources/hardware_rules.yaml`](src/tide2/resources/hardware_rules.yaml). The stage
jobs use the same rules for the actor counts and the GPU share. `tide2.runner.hardware` reads only the
machine (`os`, `psutil`, `nvidia-smi`, and the container limits). It does not ask Ray, so Ray's own
`num_cpus` does not matter; `LocalJobRunner(num_cpus=..., num_gpus=...)` overrides what was detected.

**Recommendations only fill knobs you left unset.** Any value you pass — Python
kwarg, CLI flag, or YAML key — wins unconditionally and is never overridden,
clamped, or corrected. Every run logs the resolved table, and each knob shows where it came
from: `USER`, `default`, or the name of the rule that set it:

```text
Detected: 16 CPU | 62.7 GB RAM | 1× NVIDIA L4 (22.5 GB)
Rules:    cpu-stages, gpu   Model: stanford-med-hdr/tide2-sentry-clinical-ner (measured, L4)

 stage        knob                       value   source
 transformer  num_transformer_actors         3   gpu
 transformer  num_gpus                    0.33   gpu
 recognizer   num_actors                    14   cpu-stages
 recognizer   worker_num_cpus              1.0   default
 transformer  gpu_batch_size                64   USER
```

**Opt out** with `--no-hardware-autotune` (CLI), `hardware_autotune: false`
(YAML), or `LocalJobRunner(hardware_autotune=False)` (Python). The rules are then skipped and only the
safe `defaults` of the rules file apply. Benchmark protocols should pass it — a benchmark whose
settings change with the host is not a benchmark.

#### The rules file

A setting is chosen in four steps:

1. Start from `defaults`: safe values for any machine, and the only values used when you opt out.
2. Apply **every** rule whose `when` matches the machine, from top to bottom. A later rule
   overrides an earlier one for the same setting, so general rules go first.
3. Add the batch sizes of a matching measured model (below).
4. Your own values win over all of it.

A rule matches on `min_` and `max_` limits of `cpus`, `ram_gb`, `gpus` and `gpu_ram_gb`. Its values
are numbers or small formulas that can use the same four facts. Only arithmetic, comparisons,
`x if cond else y` and `max min round int abs` are allowed:

```yaml
- name: gpu
  when: {min_cpus: 5, min_gpus: 1}
  let:
    actors_per_gpu: "max(1, min(3, int(gpu_ram_gb // 7)))"   # about 7 GB of GPU memory per actor
  transformer:
    num_transformer_actors: "gpus * actors_per_gpu"
    num_gpus: "round(1 / actors_per_gpu, 2)"
```

| Rule | Matches | What it sets |
|---|---|---|
| `cpu-stages` | more than 4 CPUs | recognizer and anonymizer actors ≈ 0.875 × CPUs (14 on 16 CPUs) ★ |
| `many-cores` | 64 CPUs or more | CPUs − 2 actors |
| `gpu` | more than 4 CPUs and a GPU | up to 3 transformer actors per GPU, by GPU memory ★ |
| `cpu-only` | more than 4 CPUs, no GPU | CPU inference: transformer actors ≈ 0.25 × CPUs |
| `cpu-only-slow-start` | 5 to 63 CPUs, no GPU | 1200 s hang timeout, since the model loads slowly on CPU |
| `low-ram` | 24 GB RAM or less | at most RAM ÷ 2 CPU actors (a cautious guess, not a measurement) |
| `tiny` | 4 CPUs or fewer | fractional CPUs **and** `enable_checkpoint=False` together, and a 1200 s timeout |

★ the reference box (16 vCPU / 1× L4 24 GB / 64 GB RAM), the only one with end-to-end measurements
behind it. The rules for 64 or more CPUs and the GPU-memory rule are extrapolated from it.

**To add hardware**: add a rule to the file, add a row to `HARDWARE_TABLE` in
`tests/test_hardware.py`, and run that file. A misspelled key is an error, not a silent no-op, and a test
checks that every knob in the file is a real parameter of its stage. To use your own file without
editing the package, set `TIDE2_HARDWARE_RULES` to its path.

#### Batch sizes are recommended only where they were measured

Transformer batch size depends on the *model*, not just the host, so `model_rules` in the rules file
is keyed by model and GPU family. **With no measured entry, no `gpu_batch_size` and
no transformer `batch_size` are emitted** — the existing default stands. CPU-stage recommendations are
model-independent and still apply. Two guards withhold even a measured entry: the GPU's
memory must clear the measured peak plus a margin, and the GPU family must match (an L4
sweep is evidence for an L4, not for a T4 or an A100).

| Model | Measured | Recommends |
|---|---|---|
| `stanford-med-hdr/tide2-sentry-clinical-ner` | L4 24 GB (6.77 GB peak) | `gpu_batch_size=64`, `batch_size=512` |
| `20260211_debertav3_finetuned` | same checkpoint, renamed | same as above; emits a `DeprecationWarning` |
| all other registry entries | no | nothing |

`20260211_debertav3_finetuned` is the pre-publication name for the canonical
checkpoint. Both registry entries are kept intact because they differ in
`DEFAULT_EXPLANATION`, which reaches recognizer output — switching names changes
that string, so the deprecation warns and redirects rather than collapsing them.

**To add a model**: run the sweep in `scripts/benchmark_stage_throughput.py` on
the target GPU, record wall time and peak VRAM per batch size, and add one
`model_rules` entry to the rules file. Alias a name only on
confirmed checkpoint identity (diff the registry entries), never on name
similarity.

### When a note fails

Every stage writes one row per input row. A note that cannot be processed is
recorded in the row instead of being dropped, and an anonymizer problem never
leaves unmasked text behind.

`processing_status` is the worst status across stages: `success`, `degraded` or
`failed`. `stage_status_json` holds one entry per stage that handled the row, for
example `{"anonymizer": {"status": "degraded", "reason": "AGE"}}`. A `reason` is
an exception class and a fixed code, or entity types; it never contains note text
or an exception message.

| What happened | Output row | Status |
|---|---|---|
| An entity has no applicable anonymization path (an age format that is not recognized, a date that cannot be parsed, an unknown entity type) | The entity is replaced by `[ENTITY_TYPE]`; the rest is anonymized normally. An entity type that is not an upper-case identifier of up to 64 characters (`A-Z`, `0-9`, `_`), or that is the text of its own span, is written as `[ENTITY]`. | `degraded` |
| An operator raises while anonymizing one entity, or `jitter_required` is set and the jitter is missing | That entity (all dates, for jitter) becomes `[ENTITY_TYPE]`; the rest is anonymized normally. | `failed`, with the entity and exception class |
| A note's recognizer results or patient identifiers are malformed, a span is outside the text, or a stage raises for that note | Null results and null `anonymized_note_text`. | `failed`, with the stage and reason |
| The GPU forward fails after the OOM recovery | Every note of that batch has null results. | `failed` (`transformer`) |
| A stage receives a row that already failed | The row passes through unchanged. | `failed` |

No text is removed without a placeholder, and a failed row never carries the
original text of the anonymizer output.

**What to do.** `success` and `degraded` rows are complete. A `failed` row with
anonymized text has masked entities and can be used. A `failed` row with null
text must be processed again. The output has no original `note_text`, so take the
failed `row_id` values from the output and select those rows from your original
input. Write them as a new input and run with a new `<run_id>`. Do not copy the
`processing_status` or `stage_status_json` columns from the output into the new
input: a stage passes a row marked `failed` through unchanged, so the row would
stay failed. Failed rows are committed to the checkpoint like any other row, so
resuming a run does not retry them.

**Jitter column.** The anonymizer output has a `jitter` column: the date shift in
days that was applied, taken from the input or derived. It is null when dates were
masked or the row failed. It is a debugging aid, not part of the released data: with
`anonymized_note_text` it undoes the date shift, and with a `birth_date` every capped
date equals the birth date plus `max_age` years plus the jitter, so the real birth
date can be recovered from any capped date and this column. Give it the same access
control as `salt.bin` and `key.bin` and drop it before release, so that whoever
receives the data gets shifted dates only. `patient_id` is written as a string,
whatever its input type.

**Jitter range.** `--min-jitter-days` (default 3, the lowest allowed) and
`--max-jitter-days` (default 180) set the absolute size of the date shift for
anonymizer and pipeline runs. Rows without a patient id get a random shift in the
same range. The derived shift depends on the range, so keep it constant within one
dataset or the same patient gets a new shift. A `jitter` value given in the input
is used as it is; a value below 3 days in absolute terms masks the date.

**Known limitations**

- All input files must have the same columns. The column list is read from the
  first file; a later file without `jitter`, `patient_identifiers`, `patient_id`
  or `row_id` gets nulls for them without an error.
- A note that crashes or hangs a worker is not a per-note failure. Ray retries the
  worker and then aborts the job (`max_errored_blocks` is 0); a hang stops at the
  no-progress timeout below. There is no per-note timeout.
- Malformed items in an otherwise valid LLM response are skipped with a warning.
  Known-value lists above the per-type caps (`acc_num` 1000, `csn_id` 1500, `har`
  700, 200 otherwise) are truncated with a warning, and unsupported
  `patient_identifiers` keys are ignored.
- Some values are left unchanged on purpose: stopwords and single letters,
  titles and suffixes without a name, standalone months and years, gestational
  ages and single characters. A standalone birth year over 89 passes through.

### Date formats

Dates are shifted by the per-patient `jitter` (whole days) and keep the format of
the input: numeric or named month, full or abbreviated name, case, zero padding,
ordinal suffix, the word `of` and the separators. The time of day, the `T`
separator, the timezone and the surrounding text are kept as they are. A weekday
name is rotated by the same jitter, so it stays consistent with the shifted date
and does not reveal the original weekday. Every date in a value is shifted.

> **Output changed in this release.** Earlier versions rewrote the format and
> mis-shifted some inputs: compact `yyyymmdd` dates were read as the wrong
> month and day, `15 March 2023` lost its day, the time, timezone, weekday and
> surrounding text were dropped, and yearless or two-digit-year dates depended on
> the run date. Date output for those inputs differs from earlier versions. Plain
> `YYYY-MM-DD` output is unchanged.

| Input | Jitter | Output | Note |
|---|---|---|---|
| `2023-03-15` | +5 | `2023-03-20` | ISO dates are shifted exactly |
| `2023-03-15T23:30:00-07:00` | +5 | `2023-03-20T23:30:00-07:00` | time and timezone are kept |
| `2023-03-15 10:30` | +5 | `2023-03-20 10:30` | time of day is kept |
| `Wed 2023-03-15` | +5 | `Mon 2023-03-20` | weekday rotated by the jitter, form and case kept |
| `Visit on 2023-03-15 at noon` | +5 | `Visit on 2023-03-20 at noon` | surrounding text is kept |
| `20231105` | +5 | `20231110` | compact `yyyymmdd` |
| `3/5/2023` | +5 | `3/10/2023` | padding follows the input |
| `03/05/2023` | +5 | `03/10/2023` | |
| `15 March 2023` | +5 | `20 March 2023` | day-first with a month name |
| `15-MAR-2023` | +5 | `20-MAR-2023` | month form and case are kept |
| `MARCH 15, 2023` | +5 | `MARCH 20, 2023` | |
| `March 15th, 2023` | +5 | `March 20th, 2023` | the ordinal suffix appears only when present |
| `March of 2023` | +112 | `July of 2023` | `of` appears only when present |
| `12/31/99` | +5 | `01/05/00` | two-digit years: 00-29 is 20xx, 30-99 is 19xx |
| `Feb 29` | +5 | `Mar 5` | no year in the output; a leap year is used to shift |
| `2023-03` | +112 | `2023-07` | month-only dates are shifted from the 15th of the month, by design |
| `2023` | +5 | `2023` | a year alone is not shifted, by design (Safe Harbor allows the year) |
| `13/45/2020` | +5 | `[DATE]` | not a date: `[DATE]`, and the row is `degraded` |

A numeric date that starts with 01-12 is read as month first (`mm/dd/yyyy`); a
leading 13-31 is read as day first. A shifted two-digit year keeps two digits, so a
result that crosses the 29/30 pivot (December 2029 to January 2030) reads in the
other century. The pivot can be changed with the `two_digit_year_pivot` operator
parameter.

**Ages over 89 (Safe Harbor).** Give the input a `birth_date` column (the real
birth date, as a date or an ISO `YYYY-MM-DD` string) and every full or month date
after the patient's 90th birthday is capped: the jitter is added first, and a
shifted date later than the shifted 90th birthday (birth date plus 90 years plus the
jitter) becomes that date, so no shifted date shows an age over 89. All events after
it land on the same day, so their order and intervals are lost. The birth date
itself and earlier dates are only shifted. `--max-age` (default 90, 1 to 150) changes
the birthday; `--max-age -1` turns the cap off, also when a `birth_date` is given, and no
missing-birth-date warning is logged. The CLI, the runners and `AnonymizationPolicy` reject any other value before
the job starts.
The column
travels through the stages like `jitter` but is never written to the anonymizer
output. For cells, pass `birth_date` to `anonymize_cell` and `max_age` in its `policy`.

This is a per-event cap, not a Safe Harbor compliance guarantee on its own. Year-only
and yearless values are not capped, so a note that holds a shifted birth date and a
bare year (`1930-06-20` and `2023`) can still imply an age over 89. Ages written as
text ("92-year-old") are not dates and are not covered. Other values that indicate an
older age need their own generalization. Without the column, or with a null value,
dates are shifted but not capped and a warning is logged; such a run is not Safe
Harbor compliant for patients over 89.

| Input | `birth_date` | Jitter | Output |
|---|---|---|---|
| `2023-03-15` | `1930-06-15` | +5 | `2020-06-20` (90th birthday + 5) |
| `March 10th, 2023` | `1930-06-15` | +5 | `June 20th, 2020` |
| `2019-01-10` | `1930-06-15` | +5 | `2019-01-15` (before the 90th birthday) |
| `2023` | `1930-06-15` | +5 | `2023` |

**Day, month and year columns.** A day, month or year stored on its own cannot be
shifted alone (day 31 plus 5 days depends on the month and year). Use the entity
types `DATE_DAY`, `DATE_MONTH` and `DATE_YEAR` with `anonymize_cell` and pass the
row's real full date as `full_date` (a date, an ISO string, or a timestamp). The
cell value only gives the format (zero padding, full or abbreviated month name and
case, two- or four-digit year); the result is that part of the shifted full date,
with the same jitter and `birth_date` cap as the full-date column. Passing the
same `full_date` is not enough to keep the parts and the full-date column
consistent: they must also get the same jitter. Pass the same non-null
`patient_id` (with the same salt, key and jitter range) to every related call, or
compute one jitter per row and pass it as `jitter` to every call. Without a
`patient_id` or `jitter`, each call draws its own random shift and the parts do
not line up. Unlike a year in free text, a year column is
shifted, because it can change across 1 January and with the cap. A value that is
not that part of `full_date`, or a null `full_date`, becomes `[DATE]`; a
`full_date` that is not a date becomes `[DATE_DAY]` (and so on).
`anonymize_cell` returns only the value: it does not log the error and does not
mark a row as failed. These types are for structured cells only; the note pipeline does not
produce them. A four-digit year below 1000 is not zero padded, which is outside the
supported range (the date patterns cover 1900 to 2099).

| Entity type | Value | `full_date` | Jitter | Output |
|---|---|---|---|---|
| `DATE_DAY` | `30` | `2023-03-30` | +5 | `4` |
| `DATE_MONTH` | `03` | `2023-03-30` | +5 | `04` |
| `DATE_MONTH` | `March` | `2023-03-30` | +5 | `April` |
| `DATE_YEAR` | `2023` | `2023-12-30` | +5 | `2024` |
| `DATE_DAY` | `29` | `2023-03-30` | +5 | `[DATE]` (not the day of `full_date`) |

### What happens when a run wedges

Hang protection operates at the Ray Data execution level via `NoProgressGuard`:

- **Default timeout**: 600 seconds (~10× the slowest stage). If no operator in the
  pipeline moves a block or emits an output for 600s, Ray Data raises `ExecutionTimeoutError`
  and the run fails immediately rather than silently dropping rows.
- **Raising or disabling the timeout**: For long wait times (e.g. cluster capacity delays
  or unusually slow UDFs), raise the timeout via `--no-progress-timeout <seconds>`
  (or in YAML config `no_progress_timeout_s: <seconds>`). Set `-1` to disable the guard.
- **Legacy per-batch timeout**: `--batch-timeout` (formerly 120s) is no longer supported; passing it
  prints an error and exits with code 2. Individual slow notes no longer cause entire batches to be discarded.
- **Caveat on shuffle operators**: Ray Data's `NoProgressGuard` automatically disables itself
  if the plan topology contains an `AllToAllOperator` or `HashShufflingOperatorBase`. Standard
  pipeline stages and checkpointed pipelines retain active guard protection on primary execution.


### Interactive Visualizer

TIDE 2.0 includes a Streamlit visualizer for inspecting clinical notes before and after de-identification side by side, with highlighted PHI entities, recognizer/entity filtering, and tabular metadata breakdowns.

```bash
# Launch visualizer pointing directly to a pipeline output directory
tide2-visualizer ./data/output

# Or launch pointing to an individual Parquet file
tide2-visualizer ./data/output/anonymizer_output/part-0.parquet

# Or launch with blank interface
tide2-visualizer
```

The visualizer auto-detects **Parquet pipeline stages** (`merged_recognizer_output`, `llm_recognizer_output`, `recognizer_output`, `anonymizer_output`, and `transformer_output` for note text recovery) as well as individual Parquet files or directories containing Parquet files, matching rows across stages by `row_id`.

If you also want to export human-readable JSON files from a finished pipeline run:

```bash
tide2-runner visualizer-json -o ./output
```

The command writes `cli_recognizer_json/` and `cli_anonymizer_json/` in the output
folder. Each file is named after the note's `row_id` (the `text_hash` when the
output has no `row_id`), so notes with the same text but different patients get their
own files. An id that is not a plain token (letters, digits, `_` and `-`, up to 128
characters) is replaced by its sha256 in the file name. The recognizer JSON keeps the
original `row_id` and `text_hash` in its own fields. Use `--json-dir` to write them in another folder. After a `streamed` run only
the anonymizer JSON is written, because that mode keeps no recognizer folder. In
Python, call `tide2.runner.utils.write_visualizer_json(output_dir, json_dir=None)`.

## BigQuery

Running the anonymizers on BigQuery columns through a Python UDF lives in the separate `tide2-bq` repository. It reuses
`tide2.anonymizers.cell.anonymize_cell`, which anonymizes one table cell the way `AnonymizerWorker` anonymizes a
one-span note. Its `ZIP_CODE` support (`AnonymizationPolicy(zip_mode=...)`) loads `tide2/anonymizers/zip_code.py` and
`tide2/resources/zip3_population_2020.tsv` only when a ZIP is anonymized, so a bundle for other entity types does not
need them. `FREE_TEXT` always needs them, because its location operator loads `zip_code.py`.

The entity type `FREE_TEXT` anonymizes a free-text cell (a comment or a reason column) with spans that the recognition
stages found earlier. Pass them as `recognizer_results` (the `recognizer_results_json` of the notes pipeline); the spans
index into `str(value)`, and no recognizer runs per cell. Dates in the text shift like the `DATE` cells of the row (same
`patient_id`, `jitter` and `birth_date`), and `ACC_NUM` spans use HIPS alphanumeric, or the accession hash with
`acc_num_salt` and `acc_num_study_id` when its `text_operators` uses `acc_num_hash`. The text follows the same `policy`
as a note. The result is
`None` when the spans are null, malformed or outside the text; an entity whose operator fails is masked (for example
`[PERSON]`) and the rest of the text is kept. Spans of the Faker types (email, URL, organization) get random values, so
the output for such text is not deterministic. Without `presidio-analyzer` installed, the path does not load spaCy or
torch.

## Docker Images

The `Dockerfile` builds one image, based on `nvidia/cuda:13.0.2-cudnn-runtime-ubuntu24.04`, whose entrypoint is
`tide2-runner`. The same image runs on CPU-only hosts.

```bash
make docker                  # build tide2:dev
make docker TAG=1.2.3        # build with another tag
make docker-push             # build and push (set DOCKER_REGISTRY and DOCKER_IMAGE in .env)
```

## Dependency Groups

- **`llm`**: LLM provider SDKs for the optional LLM-based recognizer (`anthropic`, `openai`, `google-genai`, `google-cloud-aiplatform`)
- **`dev`**: Development tools (`pytest`, `pytest-cov`, `ty`, `ruff`, `pre-commit`), Jupyter, and the `evaluation` libraries (`pandas`, `scikit-learn`, `scipy`, `tqdm`)
- **`evaluation`**: Evaluation/analysis libraries (`pandas`, `scikit-learn`, `scipy`, `tqdm`)
- **`test`**: Minimal test dependencies (`pytest`, `pytest-cov`)
- **`docs`**: API documentation generation (`pdoc`)

Install an optional group as an extra with `uv sync --extra <name>`, or all extras with `uv sync --all-extras`. (These same sets are also defined as `[dependency-groups]`, usable with `uv sync --group <name>`.)

Note: The full ML inference stack (`torch`, `transformers`, `spacy`) ships in the main package by default — it is required, since no model can run without it. The `llm` extra is only needed for the optional LLM-based recognizer.

## Architecture

```
tide2/
├── recognizers/              # PII detection (Presidio EntityRecognizer subclasses)
├── anonymizers/              # PII replacement (Presidio Operator subclasses)
├── transformers/             # Core NER inference engine (TransformerCore)
│   ├── core.py              # Model loading, direct inference, tokenize+window primitive, BIO aggregation
│   └── config.py            # Model configuration management
├── actors/                   # Ray actors for distributed batch processing
│   ├── transformer.py       # GPU inference actor (tokenize→window→forward) + CPU aggregation actor
│   ├── recognizer.py        # CPU recognizer actor
│   ├── anonymizer.py        # CPU anonymizer actor
│   └── llm_recognizer.py    # LLM-based recognizer actor
├── cryptographic/            # FPE, key management, date jitter derivation
├── string_parsers/           # Name/address parsing, format detection
├── runner/                   # Ray-based single-node job runner + CLI
│   ├── local_runner.py      # LocalJobRunner: transformer/recognizer/anonymizer/pipeline/llm
│   ├── cli.py               # tide2-runner CLI with YAML config support
│   ├── fault_tolerance.py   # Actor restarts, graceful shutdown
│   └── utils.py             # Runner utilities
├── cli/                      # Streamlit visualizer
├── utils/
│   ├── gcs_resource_manager.py  # GCS auto-download and caching
│   ├── gcs_connector.py        # GCS file I/O
│   ├── span_metrics.py         # Evaluation metrics and conflict resolution
│   ├── text_processing.py      # Chunking, BIO aggregation, span reconstruction
│   ├── serialization.py        # RecognizerResult <-> dict conversions
│   ├── llm_model.py            # LLM client utilities
│   ├── batch_columns.py        # Batch column constants
│   ├── constants.py            # Shared constants
│   └── resource_utils.py       # Resource path helpers
└── resources/                # Config files (model configs, name lists, etc.)
```

## Testing

```bash
# Run all unit tests (coverage report prints automatically)
uv run pytest

# Run without coverage (faster, useful when debugging)
uv run pytest --no-cov

# Run a specific test file
uv run pytest tests/test_masking_anonymizer.py

# Skip slow integration tests
uv run pytest -m "not integration"

# Skip the exhaustive FPE tests (about a minute)
uv run pytest -m "not slow"
```

Coverage is configured in `pyproject.toml` and runs automatically with `pytest`. Three reports are generated on each run:

- **Terminal**: line-by-line missing coverage printed to stdout
- **HTML**: detailed report at `htmlcov/index.html`
- **XML**: `coverage.xml` (Cobertura format)

## Documentation

### API Reference

API documentation is hosted via GitHub Pages: [https://susom.github.io/tide2-core/](https://susom.github.io/tide2-core/)

To build or preview docs locally (generated with [pdoc](https://pdoc.dev/)):

```bash
# Install docs dependencies. pdoc imports every module (including the LLM
# utilities), so the `llm` extra is required in addition to `docs`. The ML
# stack (torch/transformers/spacy) ships in the base install.
uv sync --extra docs --extra llm

# Live preview (opens a local server with hot reload)
make docs-serve

# Generate static HTML to docs/
make docs
```

Deployment to GitHub Pages is automated: the [`.github/workflows/docs.yml`](.github/workflows/docs.yml)
workflow runs `make docs` on every push to `main` and publishes the `docs/` directory as a
Pages artifact.

### Other Resources

- **Examples**: Check the `notebooks/` directory for usage examples
- **Tests**: Test suite in `tests/` directory

## Requirements

- **Dev Container**: Recommended — provides the full environment with no manual setup (requires Docker and VS Code with the Dev Containers extension)
- **Python**: 3.12 or 3.13 (required, `>=3.12,<3.14`) — 3.14 is excluded until the `spacy`/`thinc` C-extension stack and other pinned dependencies are tested against cp314 wheels.
- **Package Manager**: uv (not pip or poetry)
- **Virtual Environment**: `.venv/` (activated automatically in the Dev Container; must be activated manually for local installs)
- **Core Dependencies**: Presidio, Ray (`>=2.54`), Cryptography, Faker, Google Cloud libraries, and the ML inference stack (`torch`, `transformers>=5.0`, `spacy`) — all required and shipped in the base install

## Security Considerations

- Cryptographic operations use standard libraries (cryptography, pyca/cryptography)
- Format-preserving encryption maintains data format during encryption
- Key management supports generation, storage, and rotation
- Anonymization strategies are designed to prevent re-identification
- `--execution-mode streamed` keeps raw `note_text` in Ray's object store for the
  whole run and may spill it, in plaintext, to Ray's local spill directory. The
  host is the trust boundary in either mode — it already holds the input Parquet
  and, in `discrete` mode, the `transformer_output` and `recognizer_output` folders — so size host disk for
  it and dispose of the host's storage under the same rules as the output
  directory. If you point Ray's spill directory at a network mount or an
  object-store FUSE path, that data leaves the host; keep it on local storage.

## Contributing

Please see [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow, branching
model, commit-message conventions, and the pull request checklist. The
[Dev Container setup](#dev-container-recommended) above provisions the full
development environment (including pre-commit hooks) automatically.

## License

This project is licensed under the MIT License - see the [LICENSE-MIT](LICENSE-MIT) file for details.

## Citation

If you use TIDE 2.0 or the SHIELD benchmark in your research, please cite:

```bibtex
@article{posada2026tide2,
  title={TIDE 2.0: an open, model-agnostic engine for keyed de-identification of clinical notes},
  author={Posada, Jose D. and Datta, Somalee and Desai, Priya},
  journal={arXiv preprint arXiv:2610.07224},
  year={2026},
  url={https://arxiv.org/abs/2610.07224}
}

@article{posada2026shield,
  title={SHIELD: A Diverse Clinical Note Dataset and Distilled Small Language Models for Enterprise-Scale De-identification},
  author={Posada, Jose D. and Love, David and Datta, Somalee and Desai, Priya},
  journal={arXiv preprint arXiv:2605.03301},
  year={2026},
  url={https://arxiv.org/abs/2605.03301}
}
```

## Support

- **Issues**: [GitHub Issues](https://github.com/susom/tide2/issues)
- **Discussions**: [GitHub Discussions](https://github.com/susom/tide2/discussions)
- **Development**: See the Contributing section above

---

**Synthetic Data Notice**: All sample data included in this repository (under `notebooks/sample_data/`) is entirely synthetic and fabricated. No real patient data is included. See [`notebooks/sample_data/README.md`](notebooks/sample_data/README.md) for details.

**Note**: This toolkit is designed for research and development purposes. Please ensure compliance with relevant privacy laws and regulations (HIPAA, GDPR, etc.) when using in production environments.
