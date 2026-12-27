#!/bin/bash
# The command of the real run, with neutral paths. Run as root, on the machine of the engine and of the live-weights panel,
# from the root of this repository. The same command continues a run that died.
# --skip was added after the first 48 mutants had been measured; it leaves out 3 planned mutants of layer 35.
export LIVE_WEIGHTS_DIR=/opt/live-weights
exec /opt/live-weights/venv/bin/python -u eval_mutation.py run --engine panel \
  --battery examples/real-run/battery.json --reference examples/real-run/reference.json \
  --families zero,noise,precision --levels noise=0.3,1,3 precision=4,3,2 \
  --targets "blk.*.ssm_out.weight" "blk.*.attn_output.weight" "blk.*.attn_q.weight" "blk.*.hc_attn_up.weight" \
            "blk.6.ffn_down_exps.weight" "blk.20.ffn_down_exps.weight" "blk.34.ffn_down_exps.weight" \
            "blk.6.ffn_gate_exps.weight" "blk.20.ffn_gate_exps.weight" "blk.34.ffn_gate_exps.weight" \
  --skip "blk.35.*" --max-mutants 96 --pace 90,45 --out qwen4.json --html qwen4.html
