# batch-file-check

Validate OpenAI and Anthropic batch API request files and reconcile result files by custom ID offline before submission or downstream processing.

[![Checks](https://github.com/bde-labs/batch-file-check/actions/workflows/checks.yml/badge.svg)](https://github.com/bde-labs/batch-file-check/actions/workflows/checks.yml) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue) ![Zero Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen) ![MIT License](https://img.shields.io/badge/license-MIT-green)

## Quickstart

Run directly with `uvx` or install with `pipx` (Python 3.10+, zero dependencies):

```sh
# Run without installing
uvx --from git+https://github.com/bde-labs/batch-file-check batch-file-check openai-input path/to/batch.jsonl

# Or install as a CLI command
pipx install git+https://github.com/bde-labs/batch-file-check
batch-file-check anthropic-results path/to/requests.json path/to/results.jsonl

# Or clone the repository and run the module on bundled samples
git clone https://github.com/bde-labs/batch-file-check.git && cd batch-file-check
python3 -B -m batch_file_check openai-input samples/openai-valid.jsonl
python3 -B -m batch_file_check anthropic-input samples/anthropic-valid.json
python3 -B -m batch_file_check openai-results samples/openai-results-input.jsonl samples/openai-output-valid.jsonl samples/openai-errors-valid.jsonl
python3 -B -m batch_file_check anthropic-results samples/anthropic-valid.json samples/anthropic-results-valid.jsonl
python3 -B -m batch_file_check --json openai-input samples/openai-valid.jsonl
bash check
```

Example output for `anthropic-results samples/anthropic-valid.json samples/anthropic-results-valid.jsonl`:

```text
summary: succeeded=2 errored=0 canceled=0 expired=0 missing=0
```

## Scope and non-goals

This offline engineering demo checks made-up synthetic batch requests and reconciles results by custom ID. It does not guarantee that either vendor will accept a batch. It does not know model names, prices, or account limits. Python 3.10 or later is required; there are no third-party dependencies.

## Commands and exit codes

The input commands (`openai-input`, `anthropic-input`) check one or more files. The result commands (`openai-results`, `anthropic-results`) compare input IDs with result IDs regardless of order. The OpenAI errors file is optional. Text output lists findings; result commands also print a summary. Put `--json` before the command for structured output. Exit 0 means no errors, 1 means findings include an error, and 2 means invalid usage or a file that cannot be read as non-empty UTF-8.

## Reference assumptions and caveats

The OpenAI Batch API guide and Anthropic Message Batches API documentation (anthropic-version: 2026-10-21) were read on 2026-11-28 and re-checked on 2026-12-01. They may change. The OpenAI `openai-openapi` `manual_spec` branch, last committed 2025-04-29, lists only four endpoints; the live guide lists seven. This tool follows the seven-endpoint live guide.

Each request body must name a non-empty `body.model`, except where the OpenAI API reference documents a default for an omitted `model`. For `/v1/moderations` an omitted model is checked as `omni-moderation-latest`. For `/v1/images/edits` it is checked as `gpt-image-2.6-sunburst`, the default in the image edit reference read on 2026-12-03. The image generation reference read on the same day says to specify a model, so `/v1/images/generations` still needs `body.model`. The default model is used for the same-model check across the file.

No submission was made to check how the services report duplicate IDs, mixed models, or wrong URLs. It is also unknown whether the 200 MB and 256 MB limits are decimal or binary, so this tool uses both warning and error thresholds. Whether OpenAI rejects `stream: true` on non-moderation endpoints or accepts blank lines is also unverified.

## Contributing

Bug reports and synthetic fixtures are welcome. Open an [issue](https://github.com/bde-labs/batch-file-check/issues) or start a [discussion](https://github.com/bde-labs/batch-file-check/discussions). Run `bash check` from the repository root to verify all tests offline.
