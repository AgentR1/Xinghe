# Evaluation

[Home](../README.md) · [Training](training.md) · [Release results](../experiments/rl/release-test.csv)

## Run both benchmarks

Follow the [quick start](../README.md#quick-start) to download the model, build the holdout and start vLLM. Run from the repository root with the client environment active. ScienceWorld 1.2.3 launches its own JVM, so check `java -version` first.

```bash
python scripts/download.py --verify-only
python evaluate.py sciknoweval --out runs/sciknoweval.jsonl
python evaluate.py scienceworld --out runs/scienceworld.jsonl
```

Each command creates one JSONL file and a neighboring `.summary.json` file with aggregate scores. Use a fresh output name for each run. `--limit` selects the first N examples for a smoke test. Check `full_split` before reporting a score.

The client sends token IDs to the OpenAI-compatible completions endpoint at `http://127.0.0.1:8000/v1`. Override `--url`, `--model` and `--tokenizer` when using another server or checkpoint. Keep the tokenizer and served weights aligned. This standalone client renders the chat history each turn and evaluates sequentially. The archived runs used distributed workers.

## Protocol

| Setting | SciKnowEval | ScienceWorld |
| :--- | :--- | :--- |
| Split | Custom L3 holdout | Official test variations, easy mode |
| Unit | One answer per question | One episode per task variation |
| Count | 405 | 1,819 |
| Context | 16,384 tokens | 16,384 tokens |
| Generation | 8,192 tokens, temperature 0.6, top-p 0.95 | Greedy, 64 tokens per action, at most 40 actions |
| Metric | Correct answers / questions | Success rate and mean raw score |

**SciKnowEval.** The [split script](../scripts/prepare_sciknoweval_pilot.py) checks the original file hash, groups duplicate questions, removes ambiguous groups and splits by subject. The strict extractor accepts A–D inside `<answer>` tags or a final-answer field. Unparsed outputs count as incorrect. The development comparisons use 16 samples per question on a separate set.

**ScienceWorld.** The [harness](../src/science_posttrain/scienceworld_harness.py) provides observations, inventory, action templates, visible objects and previous turns. The canonical Qwen nonthinking prefix is retained across turns. The simulator determines whether a concrete command can execute. A score of 100 marks success. The raw mean includes negative terminal scores. An episode can end early after four repeated action–observation pairs without progress, 20 consecutive steps without improvement or context exhaustion.

## Inspect the archive

```bash
python experiments/rl/scripts/build_rl_archive.py
python -m pip install matplotlib==3.10.6
python experiments/rl/scripts/render_rl_curves.py
```

The [training archive](../experiments/rl/README.md) separates training rewards, periodic validation, full development results and release tests. The [release snapshot](../data/evaluation.json) also identifies team-reported comparison scores and their available metadata.
