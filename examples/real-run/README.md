# The real run

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../../README.md#about-the-method)*

One run on Qwen4-35B-A3B (Q8_0), served by Gufo and edited through the live-weights panel. The [main README](../../README.md#result-on-a-real-model) has the result and its limits.

| File | What it is |
| --- | --- |
| `command.sh` | The command, with neutral paths. |
| `battery.json` | The battery being judged: 8 sums. |
| `reference.json` | The reference that decides what is harm: 24 questions. |
| `run.log` | The terminal output of the last part. It starts at 48 mutants because the earlier ones came from the checkpoint. |
| `qwen4.json` | The full report, with every mutant. |
| `qwen4.html` | The same report as a page. Download it and open it in a browser. |

The questions were asked in Portuguese, so the report quotes them in Portuguese. The groups are `aritmetica` (arithmetic), `conhecimento` (general knowledge) and `linguagem` (language).
