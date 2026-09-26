# RSFaith-Bench

<p align="center">
  <strong>Right, but Can You Show It? Correct Answers from Multimodal LLMs Rarely Come with Faithful Evidence</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> |
  <a href="#data">Data</a> |
  <a href="#evaluation-workflow">Evaluation</a> |
  <a href="#metrics">Metrics</a> |
  <a href="#repository-layout">Repository Layout</a>
</p>

RSFaith-Bench checks the visual evidence a multimodal LLM states together with its
answer. Each question carries an **evidence contract**: the typed visual facts its
answer depends on, derived from the object, relation, and change annotations of six
public remote sensing datasets. The claims in a response are extracted, checked
against the annotation inside **closed scopes** (where the annotation is complete),
and matched against the contract. A response counts toward **faithful accuracy (FA)**
only if its answer is correct, none of its claims is refuted, and its supported claims
fill the contract.

This repository contains the evaluation code, the benchmark ontology, and a
600-question subset for quick checks.

[![RSFaith-Bench overview](assets/figures/overview-v3.png)](assets/figures/overview-v3.pdf)

## At a Glance

| Item | Description |
|---|---|
| Benchmark | 13,511 questions over 16,288 images, 12 question subtypes in three reasoning levels |
| Full data | [Hugging Face: anonymous-paper-submit/RSFaith-Bench](https://huggingface.co/datasets/anonymous-paper-submit/RSFaith-Bench) |
| Subset in this repository | 600 questions, 50 per subtype (`RSFaith-Bench_subset/`) |
| Metrics | AA, FA, C-CUR, M-CUR, CP (with fidelity gap, faithful share, CTR, coverage) |
| Claim extractor | Qwen3-32B, frozen, reading only the evidence text |
| License | Code: MIT. Data: CC BY-NC 4.0, see `DATA_LICENSE.md` |

## Quick Start

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD/src

python src/scripts/validate_data.py --data RSFaith-Bench_subset --expect-per-category 50
```

## Data

The subset in this repository and the full release share one record format
with question, choices, answer, image paths, scene graph, support and program fields.
The full release on Hugging Face stores each subtype's
images and scene graphs in an `assets.tar.zst` archive next to its question file;
unpack every archive in place before running the scripts:

```bash
find RSFaith-Bench -name assets.tar.zst -execdir tar --zstd -xf assets.tar.zst \;
```

Inference, evaluation and validation accept `--data` for the subset or unpacked full release. The
600-question subset is a quick-check sample; it is not the stratified 500-question
subset used for the analyses in the paper.

## Evaluation Workflow

1. **Responses.** Query a model with the paper's evidence-first prompt through an
   OpenAI-compatible endpoint. Generation parameters are sent only when given, so each
   model keeps its default generation configuration.

   ```bash
   python src/scripts/infer_api.py \
     --data RSFaith-Bench_subset \
     --model "$OPENAI_MODEL" \
     --base-url "$OPENAI_BASE_URL" \
     --api-key "$OPENAI_API_KEY" \
     --output outputs/responses.jsonl
   ```

2. **Claims.** Extract atomic visual claims with the frozen extractor. The paper uses
   Qwen3-32B served behind an OpenAI-compatible endpoint (for example vLLM); the
   extractor reads only each response's evidence text and the benchmark label space in
   `src/rsfaith_bench/ontology.yaml`.

   ```bash
   python src/scripts/extract_claims.py \
     --responses outputs/responses.jsonl \
     --model "$EXTRACTOR_MODEL" \
     --base-url "$EXTRACTOR_BASE_URL" \
     --api-key "$EXTRACTOR_API_KEY" \
     --output outputs/claims.jsonl
   ```

3. **Scores.** Verify the claims, fill the contracts, and score every question.
   Questions without a response count as unanswered.

   ```bash
   python src/scripts/evaluate.py \
     --data RSFaith-Bench_subset \
     --pred outputs/responses.jsonl \
     --claims outputs/claims.jsonl \
     --output outputs/eval.jsonl
   ```

4. **Summaries.** Aggregate overall, per reasoning level, or per subtype.

   ```bash
   python src/scripts/summarize.py --eval outputs/eval.jsonl --group overall --output outputs/summary_overall.csv
   python src/scripts/summarize.py --eval outputs/eval.jsonl --group level --output outputs/summary_level.csv
   python src/scripts/summarize.py --eval outputs/eval.jsonl --group subcategory --output outputs/summary_subcategory.csv
   ```

`infer_api.py --prompt-variant B|C` runs the answer-first and open-format prompts of
the prompt-sensitivity analysis, and `--no-image` keeps the question and prompt but
removes the image (visual-dependence control). Pass the same `--prompt-variant` to
`extract_claims.py` and `evaluate.py`.

## Metrics

| Metric | Definition |
|---|---|
| AA | Share of questions answered correctly; answers that cannot be mapped onto an option are incorrect |
| FA | Share of questions with a correct answer, no contradicted claim, and supported claims that fill the evidence contract so that it derives the gold answer |
| C-CUR | Share of questions answered correctly with at least one contradicted claim |
| M-CUR | Share of questions answered correctly with no contradicted claim but an unfilled contract |
| CP | Supported claims over supported and contradicted claims, pooled over questions |

Every correct answer is exactly one of FA, C-CUR, or M-CUR, so AA = FA + C-CUR + M-CUR.
The summaries also report the fidelity gap (AA - FA), the faithful share (FA/AA),
CTR = C-CUR / (C-CUR + M-CUR), coverage (the claim-weighted share of `support` or
`contradict` labels), and the average number of labeled claims per response.

## Input and Output

Use one model per prediction file, with unique question IDs:

```json
{"question_id":"RSF-Q00000001","model_name":"my-model","response":"Evidence: ...\nAnswer: C"}
```

Extraction produces `claims` records keyed by question ID. Empty claim lists are
valid; missing extraction records must be retried before evaluation. The evaluator
writes claim labels, contract outcomes and item metrics. Summary scores are
percentages; CTR and coverage are ratios. Unknown answers are scored incorrect.

## Tests

Python 3.10 or newer is required. After installation, run:

```bash
python -m unittest discover -s tests -v
```

## Repository Layout

```text
RSFaith-Bench/
|-- RSFaith-Bench_subset/     # 600-question subset (50 per subtype)
|-- configs/                 # benchmark metadata
|-- src/rsfaith_bench/        # prompts, extraction, verification, metrics
|-- src/scripts/             # command-line entry points
|-- tests/                   # regression tests
|-- DATA_LICENSE.md
`-- LICENSE
```

## Citation

```bibtex
@inproceedings{anonymous2026rightbut,
  title     = {Right, but Can You Show It? Correct Answers from Multimodal {LLMs} Rarely Come with Faithful Evidence},
  author    = {Anonymous Authors},
  booktitle = {Under review},
  year      = {2026}
}
```
