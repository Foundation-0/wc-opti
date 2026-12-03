"""Isolate Arm C's measured U64 increment at fixed fourth-root ZCA and group size.

Run: python -I -B scripts/paired_round04_rotation.py
Each projection receives one vote and equal weight; negative candidate-minus-
control relative output L2 is favorable. Sensitivity is descriptive, not a CI:
all projections share the held-out prompts. No timing or causal-proof claims.
"""
import csv
import json
import sys
from decimal import Decimal
from pathlib import Path
from statistics import mean, median

SOURCE = Path(__file__).resolve().parents[1] / 'experiments/round_04_h4had16_bw16_nvfp4/results.json'
CONTROL = 'w_white_zca64_opt'
CANDIDATE = 'w_white_zca64_opt_u64'
# Sealed projection values and independently rounded means are printed to six decimals.
UNIT = Decimal('0.000001')


def rotation_results():
    arm = json.loads(SOURCE.read_text(encoding='utf-8'), parse_float=Decimal)['arm_c']
    for model, rec in sorted(arm['models'].items()):
        if rec['n_test_prompts'] != arm['test_prompt_count']:
            raise ValueError(f'Test prompt count mismatch for {model}')
        projections = rec['projections']
        layers = [f'L{x}' for x in rec['layers']]
        expected = {f'{l}_{p}_proj' for l in layers for p in ('down', 'gate', 'o', 'q')}
        if set(projections) != expected or len(expected) != rec['projection_count']:
            raise ValueError(f'Unexpected projection grid for {model}')
        for codec in ('nvfp4_g16', 'nvfp4_g64'):
            values = {key: {p: data['methods'][key][codec]['rel_out_l2'] for p, data in projections.items()}
                      for key in (CANDIDATE, CONTROL)}
            for key, vals in values.items():
                if abs(mean(vals.values()) - rec['summary'][key][codec]['mean_rel_out_l2']) > UNIT:
                    raise ValueError(f'Projection mean inconsistent with stored precision: {model}/{key}/{codec}')
            delta = {p: values[CANDIDATE][p] - values[CONTROL][p] for p in projections}
            rem = {layer: mean(d for p, d in delta.items() if p.split('_')[0] != layer) for layer in layers}
            yield dict(model=model, codec=codec, n=len(delta), improved=sum(d < 0 for d in delta.values()),
                       tied=sum(d == 0 for d in delta.values()), worse=sum(d > 0 for d in delta.values()),
                       mean_delta=mean(delta.values()), median_delta=median(delta.values()),
                       omit_one_layer_min=min(rem.values()), omit_one_layer_max=max(rem.values()),
                       worst_projection=max(delta, key=delta.get), worst_delta=max(delta.values()))


if __name__ == '__main__':
    rows = list(rotation_results())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows({k: format(v, '.7f') if isinstance(v, Decimal) else v for k, v in row.items()} for row in rows)
