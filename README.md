<p align="center"><img src="docs/banner.svg" alt="eval-mutation: test your tests by damaging the model on purpose" width="100%"></p>

<p align="center">
<img alt="status: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platform: Linux and Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-3a7bd5">
<img alt="engine: Gufo, through live-weights" src="https://img.shields.io/badge/engine-Gufo%20via%20live--weights-5fd0ff">
<img alt="models: GGUF" src="https://img.shields.io/badge/models-GGUF-5fe08a">
<a href="https://github.com/Aero-by-AI/eval-mutation/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/Aero-by-AI/eval-mutation/actions/workflows/tests.yml/badge.svg"></a>
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**eval-mutation** tests your tests. It takes a local model that is already loaded, damages it on purpose, one tensor at a time, and asks your questions each time. A second, broader set of questions decides whether the damage was real. In the end you know which real degradations your questions noticed and which ones they let through. Every change is undone before the next one.

<p align="center"><img src="docs/report.png" alt="The report page of the real run: verdict partial, 3 of 5 degradations caught, 93 mutants, and bars comparing the battery with random batteries of the same size" width="100%"></p>
<p align="center"><sub>The report of the real run below: 8 sums judged against 24 broader questions, on Qwen4-35B-A3B.</sub></p>

[Why](#why) · [Result on a real model](#result-on-a-real-model) · [Quick start](#quick-start) · [Use it on a real engine](#use-it-on-a-real-engine) · [Safety](#safety-on-a-real-engine) · [Options](#options) · [How it works](#how-it-works) · [Limits](#limits) · [Not tested](#not-tested) · [Credits](#credits)

<a id="about-the-method"></a>

## About the method: exploratory experimentation

The studies and tests in this repository are done by *exploratory experimentation*: they start from an initial concept, not from ready-made theory, and follow what the experiments show. You cannot reach a completely new place with a manual that already tells you what the road is like and how it works.

So you will find fanciful names and analogies inside scientific parts, sometimes for things that already have a technical name. Here, for example, a *mutant* is the model with one tensor damaged. The name shows how the idea was explored. What supports each result is the measurements, controls and limits written next to it.

## Why

People requantize, merge, prune and edit local models, run their usual questions, see the same score and move on. "The score did not change" only means something if those questions would have changed for a worse model. This measures that:

- **How much real damage do my questions notice?** One score, with subtle damage kept apart from the kind that destroys the model.
- **Where are they blind?** The groups of questions that broke while yours said nothing.
- **Are they better than a random pick of the same size?** Random batteries are scored next to yours.
- **Can I run fewer?** `distill` picks a few items and checks them on damage the choice never saw.

A **battery** is a list of questions with known answers. A **mutant** is the model with one tensor damaged.

## Result on a real model

One run on Qwen4-35B-A3B (Q8_0), served by Gufo on an AMD Strix Halo mini PC with Ubuntu. The battery being judged had 8 arithmetic questions. The reference had 24: arithmetic, general knowledge and language.

| | |
| --- | --- |
| Untouched model | 8 of 8 and 24 of 24 right; 4 runs with nothing changed gave no false alarm |
| Mutants measured | 93: tensors zeroed, with noise, or rounded to fewer bits |
| No degradation shown | 88 |
| Degraded the model | 5 |
| **Caught by the 8 sums** | **3 of 5** (verdict: partial) |
| Random batteries of the same size | 54% on average, from 0% to 100% |

- **Caught:** three changes to `attn_q` and `attn_output` in layers 27 and 31. They broke sums.
- **Missed:** strong noise on `ffn_gate_exps` in layers 6 and 34. One broke a knowledge question, the other a language question, and a battery made only of sums has no way to see that.
- **Largest harm by one mutant:** 4 of the 24 reference questions.
- **Zeroing a whole 272 MB expert tensor**, tried on three of them, broke none of the 24.
- **Afterwards**, the first and last 64 KB of each of the 507 tensors the panel offered were compared between GPU memory and the file. All were equal.

**What this does not show.** Five degradations are very few, so 3 of 5 says little about this battery, and the gap to the random batteries means nothing. The 24 questions are too easy for a model of this size. The run shows that the tool works from end to end on a real engine. It is not a finding about the model.

Three planned mutants on layer 35 were left out with `--skip`. On two earlier attempts the same day, the whole machine reset a few seconds after the first edits of `blk.35.attn_output.weight` (chipset reset reason `0x08000800`). The cause is not known, and we did not try to reproduce it. The same panel had edited that tensor before, by other means, without a reset. The checkpoint exists because of this: the 48 mutants measured before the second reset were kept.

The report, the batteries, the log and the command are in [`examples/real-run`](examples/real-run).

## Quick start

No GPU and no model needed: the project brings a toy model whose answers really depend on its weights. You need Python 3.9 or newer and numpy.

```
git clone https://github.com/Aero-by-AI/eval-mutation
cd eval-mutation
pip install numpy
python examples/make_example.py
python eval_mutation.py run --engine toy:examples/toy.gguf --battery examples/battery-blind.json --reference examples/reference.json --out blind.json --html blind.html
```

The toy has three skills in separate layers, and this battery asks nothing about the third one, "opposites". The output, without the progress lines:

```
Battery: partial. Caught 29 of 47 (62%) of the real degradations.
  subtle        26 of 44 (59%)
  catastrophic  3 of 3 (100%)
  half 1 / 2    13 of 21 (62%) / 16 of 26 (62%)
  random batteries of the same size: mean 80%, from 64% to 91% (20 drawn from the reference)
  same, harm judged only by items outside the random battery: random 79%, yours 65%
Mutants: 120 = 29 caught + 18 missed + 73 no degradation shown + 0 vanished.
False alarms on 4 no-op runs: 0% at a drop of 1 item(s).
Broken in the reference while the battery stayed silent: opposites (48 item breaks; 0 battery items), young (9 item breaks; 6 battery items), capitals (1 item breaks; 6 battery items).
```

It names the hole: "opposites". `examples/battery-complete.json` has the same size and asks about all three skills. It catches 32 of 47 (68%) of the same degradations.

**A smoke test out of a large battery:**

```
python eval_mutation.py run --engine toy:examples/toy.gguf --battery examples/battery-large.json --reference examples/reference.json --out large.json
python eval_mutation.py distill --from large.json --size 6 --write smoke.json --html smoke.html
```

```
Smoke test of 6 of 48 items: useful.
                          selection half   held-out half
degrading mutants                     25              22
chosen items                         80%             82%
full battery                         80%             91%
random subsets, mean                 41%             40%
random subsets, best                 72%             82%
Random subsets at least as good on the held-out half: 1 of 200.
```

Trust the held-out column: the other one is where the items were chosen.

## Use it on a real engine

> [!WARNING]
> This changes the weights of a running model. While a mutant is in place the answers come from a damaged model, and the panel closes the model's port to the other programs of that machine. Use an engine that nobody else is using, on a machine where a sudden reset would not cost you work.

You need Linux, root, and [live-weights](https://github.com/Aero-by-AI/live-weights) running next to the engine. The panel does the writes, and must be at its usual address, `127.0.0.1:8198`.

```sh
sudo LIVE_WEIGHTS_DIR=/path/to/live-weights python3 eval_mutation.py run --engine panel \
  --battery my.json --reference broad.json --max-mutants 60 --pace 90,45 --out report.json --html report.html
```

- **`LIVE_WEIGHTS_DIR`** is the folder the panel runs from. Edits are handed over through its `edicoes/` folder.
- **The owner key** of the panel is read from `/etc/pesos-vivo/pesos-dono.chave`, which the panel creates on its first start. If yours is somewhere else, add `LIVE_WEIGHTS_KEY=/path/to/the/key/file`: the path of the file, not the key.
- **Python** needs numpy. The one in the panel's own `venv` has it.

A battery is a JSON list, or one object per line:

```json
[{"prompt": "What is 49 + 14? Answer with the number only.", "expect": "63", "group": "arithmetic"},
 {"prompt": "What is the opposite of hot? One word.", "expect": ["cold", "chilly"], "group": "language"}]
```

An answer is right when it contains `expect`, ignoring case; a list means any of them. `group` is optional and gives the blind spots. The reference should be broader than your battery, have more items and share none with it.

## Safety on a real engine

- **The panel does every write.** The app never writes to GPU memory beside it. It reserves the weights for the whole run and refuses to start if anything is already edited.
- **The way back is on disk before any byte changes.** A journal next to the report says where the original bytes of each tensor are.
- **Every tensor goes back before the next mutant.** The app then checks that the panel lists nothing else as edited, and stops if the list is not the expected one. This trusts the panel's list; it does not read GPU memory. To compare the memory itself, see below.
- **Checkpoint.** Each measured mutant is saved to disk at once. The same command continues where the run died.
- **Pacing.** `--pace 90,45` works for 90 seconds, then rests for 45 with every weight back in place.
- **Skip.** `--skip "blk.35.*"` leaves tensors alone. The report lists what was left out.

**To stop a run,** press Ctrl+C or send the normal stop signal (`kill PID`, SIGTERM). The weights go back, and the checkpoint stays. A stop that arrives while the panel is writing a tensor waits for that write to end, so no tensor is left half written.

**If the run was killed or the machine went down:**

```sh
sudo LIVE_WEIGHTS_DIR=/path/to/live-weights python3 eval_mutation.py restore --engine panel:recover --journal report.journal
```

`panel:recover` accepts the tensors that are still edited and puts them back. If the model was loaded again in the meantime, the damage is already gone: nothing is written and the journal is cleared. Then repeat the `run` command to continue.

**To compare GPU memory with the file,** the first and last 64 KB of each tensor, run this as root from the repository folder, with `LIVE_WEIGHTS_DIR` set:

```python
from lwkit import engines

e = engines.PanelEngine()
e.hold('check', 'final check of the weights')
try:
    print('different from the file:', e.check_memory())
finally:
    e.release()
```

## Options

`run` damages the model and judges the battery:

| Option | Default | What it does |
| --- | --- | --- |
| `--engine` | required | `toy:PATH`, the toy model. `panel`, a real engine through live-weights. `live` or `live:PID`, writes the memory itself, only where no panel is running; [never run](#not-tested). |
| `--battery` | required | The battery being judged. |
| `--reference` | required | The broader battery that decides what is harm. |
| `--families` | `zero,noise,precision,bitflip` | Kinds of damage. |
| `--levels` | `noise=0.1,0.3,1 precision=6,4,3 bitflip=1,16,256` | How strong. Families you do not list keep their default. |
| `--targets` | every layer tensor | Tensor names, `*` allowed: `--targets "blk.*.attn_q.weight"`. |
| `--skip` | none | Tensor names not to touch. The rest of the plan stays the same, so a saved run still continues. |
| `--max-mutants` | 120 | Above this, mutants are picked evenly over layers, kinds of tensor, families and levels. |
| `--seeds` | 0 | `0,1` tries two draws of noise and bit flips. The one at the start of the list also drives every random choice. |
| `--min-drop` | 1 | Items the reference must lose, net, to call it harm. |
| `--alarm-drop` | 1 | Items your battery must lose, net, to raise the alarm. |
| `--alarm` | 0 | False-alarm rate allowed on the runs with nothing changed. |
| `--noops` | 4 | How many of those runs. |
| `--control-batteries` | 20 | Random batteries to compare with. |
| `--pace` | no rest | `WORK,REST` in seconds. |
| `--checkpoint` | next to `--out`, `.partial.json` | Where measured mutants are kept. Removed when the report is written. One from a different plan, model or battery is ignored and replaced. |
| `--journal` | next to `--out`, `.journal` | Where the way back is kept. |
| `--out`, `--html` | `report.json`, none | The full report, and the page. |

`distill` picks a smoke test from a report. It needs no engine:

| Option | Default | What it does |
| --- | --- | --- |
| `--from`, `--size` | required | The JSON report of a `run`, and how many items to keep. |
| `--write` | none | Saves the chosen items as a battery. |
| `--seed`, `--random-subsets` | 0, 200 | The split in halves, and how many random subsets to compare with. |
| `--out`, `--html` | none | The full result, and a page. |

`restore` puts the weights back after a run that was killed: `--engine`, and `--journal` (default `report.journal`).

## How it works

1. **Clean run.** Both batteries are asked on the untouched model.
2. **No-op runs.** They are asked again with nothing changed, and again after writing identical bytes. If a score drops here, that is a false alarm, and the drop needed is raised until the rate is within `--alarm`.
3. **Mutants.** Each one changes one tensor:

   | Family | Change | Storage types |
   | --- | --- | --- |
   | `zero` | every byte zero | all |
   | `noise` | Gaussian noise, level × the tensor's own standard deviation | F32, F16, Q8_0 |
   | `precision` | values rounded to a grid of that many bits, per 32 values | F32, F16, Q8_0 |
   | `bitflip` | that many random bits flipped | all |

4. **Both batteries again,** then the tensor goes back.

Each mutant ends in one of four classes, and only the last two count:

| Class | Meaning |
| --- | --- |
| vanished | the change was too small for the storage type: no byte moved |
| no degradation shown | bytes changed, the reference did not drop |
| caught | the reference dropped and your battery raised the alarm |
| missed | the reference dropped and your battery stayed silent |

**Score = caught / (caught + missed).** The verdict is `sensitive` from 90%, `blind` under 50%, `partial` in between, and "not enough degrading mutants to judge" with fewer than 5.

**Reading the report:**

- **Subtle and catastrophic:** catastrophic means the reference lost half or more of its right answers. Anything notices those, so read the subtle line.
- **Random batteries** are drawn from the reference, which also decides what is harm, so the plain comparison favours them. The other one removes that: harm is judged only by the items outside each random battery.
- **The two halves** are split before any result is known. If their scores are far apart, the score depends on which tensors were hit.
- **p** in the list of missed degradations is the exact McNemar test for that one mutant, not corrected for the number of mutants.
- **The JSON** has everything, including which item broke on which mutant and the text of both batteries.

`distill` splits the degrading mutants in two halves, with each tensor in only one. On one half it adds, one at a time, the item that catches the most mutants not caught yet. The other half only measures the result.

## Limits

- **The score is about these artificial defects.** A bad merge or a wrong chat template can look different.
- **The reference is the judge.** Harm it does not ask about is not seen, and items it shares with your battery inflate the score (the report counts them).
- **With `--min-drop 1`, one changed answer counts as harm.** For firmer claims use a larger reference and a larger drop.
- **K-quant tensors (Q4_K, Q6_K and so on)** only get `zero` and `bitflip`. The report counts what was skipped.
- **Levels compare inside a storage type,** not across types: `zero` and `bitflip` are not equally strong on each one.
- **Four no-op runs** cannot show a false-alarm rate finer than 25%. Raise `--noops` if your engine is not deterministic.
- **An edit the engine ignores looks harmless.** If an engine works from its own converted copy of a tensor, damage to the original changes nothing and lands in "no degradation shown".
- **A load that fails halfway in the panel:** the app asks the panel to put back every tensor of that load, listed as edited or not, and stops with the error. If the panel cannot put one back either, the journal stays and `restore` tries again. This is tested on the stand-in for the panel only.
- **The port is closed only on port 8091, and only to programs on the same machine that do not run as root.** If your engine listens on the network, other computers can still reach it.
- **Short answers only.** On a real engine each answer is cut at 24 tokens, with thinking off and temperature 0.
- **Every mutant asks both batteries in full.** In the real run that was about 5 seconds per mutant with 32 questions, without the rests.

## What was tested

| What | Where | Result |
| --- | --- | --- |
| The app (`tests.py`) | toy model, Windows 11, Python 3.14 | 28 of 28 |
| The shared kit (`lwkit/tests.py`), with a stand-in for the panel | same | 17 of 17 |
| The shared kit, an earlier version | Linux, on the machine of the real run | 15 of 15 |
| `run --engine panel` | Gufo, Qwen4-35B-A3B Q8_0 | [the run above](#result-on-a-real-model) |

### Not tested

- **`--engine live` has never run.** It is for an engine with no panel on it, and refuses to start when it finds one.
- **One machine, one model, one engine.** Nothing else was tried, `llama-server` included.
- **The public live-weights.** The run used our working copy of the panel. The routes and fields are the same in the public code, which we compared by reading, but this app has not run against a fresh clone of it. The public panel finds fewer tensors, so the same command can give another plan.
- **On a real engine:** `bitflip`, tensors that are not Q8_0, stopping in the middle, and `restore` with damaged weights still in place. In the real run `restore` only met a model that had been loaded again. The rest is tested on the toy model or on the stand-in for the panel.
- **`distill` on a real model.** The real run had only 5 degradations, too few to split.
- **K-quant tensors:** only the rule that skips them, with a made-up list of tensors.

<details>
<summary><b>Run the tests</b></summary>

```
python tests.py
python lwkit/tests.py
```

They build the toy model and check the plan, each kind of damage, the classes, the way back after an error, a stop and a crash, the checkpoint, skipping, pacing, `distill` and the command line. No model, GPU or root needed.
</details>

## Credits

### Made by Josué Iñaki Pico (Aero-by-AI)

**eval-mutation** is created and maintained by [Josué Iñaki Pico (Aero-by-AI)](https://github.com/Aero-by-AI). Editing the weights of a model in GPU memory while it runs is the idea by Josué Iñaki Pico (Aero-by-AI) behind [live-weights](https://github.com/Aero-by-AI/live-weights), and this tool is built on it. These parts are our own work:

| Tool | What it does |
| --- | --- |
| Reversible mutants | Damage to one tensor of a loaded model, with a journal and a checked way back. |
| Reference as judge | A second battery decides which damage was real harm, and only that counts. |
| Fair random batteries | The comparison where harm is judged only by items outside the random battery. |
| Distill | A small smoke test, measured on damage the choice never saw. |
| Checkpoint, pacing and skip | Long runs that survive a crash and give the machine a rest. |
| Toy model | A small model computed with numpy, for trying and for tests. |

### From others

The code is our own; no third-party file was copied.

| Here | From | License |
| --- | --- | --- |
| The idea of mutation testing for neural networks: damage the model to judge its tests | [DeepMutation](https://arxiv.org/abs/1805.05206) (Ma et al., 2018). This tool applies it to the weights of a loaded local model, with a reference battery deciding what is harm | |
| The paired test | McNemar's exact test, a known technique | |
| The engine of the real run | [Gufo](https://github.com/gufo-org/gufo) | MIT |
| The model of the real run | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Qwen, converted to GGUF | Apache-2.0 |
| The file format of the models | [GGUF](https://github.com/ggml-org/ggml), from ggml and llama.cpp | MIT |

## Other tools by Josué Iñaki Pico (Aero-by-AI)

- [live-weights](https://github.com/Aero-by-AI/live-weights): edit the weights of a model while it is running.
- [partial-load](https://github.com/Aero-by-AI/partial-load): decide how much of a model is really loaded, while it runs.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): breakpoints for a language model that is already running.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): read everything a GGUF file says about a model, and compare two files.
- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): see the weights of a model as shapes.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): look inside every expert of a GGUF model without loading it.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): the editing methods as a small numpy library.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): what changed between two GGUF files, tensor by tensor.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): learn how a model works inside, with interactive 3D pages.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): which experts of one layer match the experts of another, from the model file alone.
- [trail-map](https://github.com/Aero-by-AI/trail-map): how long each SSM head of a model tends to remember, from the model file alone.
- [part-cards](https://github.com/Aero-by-AI/part-cards): what each type of tensor reads, writes and computes, with the line of engine code that shows it.
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): read and edit the weights of a language model while it runs.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): let the model work on its own weights inside a closed box, and undo everything at the end.

## Updates

- **27 Dec 2026:** License changed to MIT.
- **26 Dec 2026:** First public version.

## Community

Questions, results and ideas are welcome on the [Live weights Discord](https://discord.gg/Xqzf6Md7jb).

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), Bitcoin network only:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Send more than 0.000005 BTC: smaller amounts may not be credited.

**USDT, BNB Smart Chain (BEP20) only:**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Send more than 0.01 USDT: smaller amounts may not be credited.

**USDT, Tron (TRC20) only:**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Send more than 0.01 USDT: smaller amounts may not be credited.

## License

[MIT](LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI).
