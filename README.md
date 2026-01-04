QB-Bench
===

Given a [quizbowl](https://en.wikipedia.org/wiki/Quiz_bowl) pyramidal tossup
(clues in decreasing order of difficulty) and a model,
run the model repeatedly with two tools:
1. fetch $n$ more words,
2. submit answer.

Given modern pretraining, we expect all models to get 100% accuracy
(with some error due to tool calling mistakes or knowledge cutoff on current events).
So we are mainly interested in the number of tool calls and
the number of words revealed.

We use ACF Winter 2025 as a noncontaminated dataset.

## Results

### Accuracy

![Accuracy plot with most models getting 100%, with just a few mistakes from gpt-5-mini and claude 4.5 haiku](results/plots/accuracy.png)

### Average fraction revealed

![Avg fraction revealed plot with gemini doing very well, gpt-5-mini doing ok, and the rest of the models doing poorly](results/plots/avg_fraction_revealed.png)

### Score

Given the baseline of $5$ words per tool call (explicit example in the system prompt),
we measure $5 \,\times$ Avg num tool calls $+$ Avg num words revealed as a score.
If it is interesting, plots of the raw numbers of tool calls and words revealed are available in the `results/plots` directory.

![Score plot that is close to the average fraction revealed plot, with gemini doing very well, gpt-5-mini doing ok, and the rest of the models doing poorly](results/plots/avg_score.png)

System prompt is normalized across models (see `src/models.py`).
It is possible that some models (e.g. Anthropic)
would perform better with more direct wording in the system prompt, but the system prompt
is already quite explicit about what the model is being graded on.
Nevertheless, this benchmark seems to give a rough estimate of the risk aversion of a model.

## Runbook

### Prerequisites

- Python 3.12
- Api keys for the providers desired (e.g. OpenAI, Anthropic, Google, Together).

### Installation

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

### Usage

To dump data by scraping pdfs:
```bash
python3 src/parse_pdf.py
```

To run the eval:
```bash
python3 src/main.py
    --provider <provider> \
    --model <model> \
    --questions "data/acf_winter_2025.jsonl" \
    --num_rollouts_per_prompt 3 \
    --limit 330 \
    --parallelism <parallelism> \
    --output <output>
```

