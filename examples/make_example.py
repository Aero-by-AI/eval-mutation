"""Writes a toy model and its batteries next to this file (or in the folder given as argument).

The model has three skills, each in its own block of the hidden vector and in its own layers:
    capitals   layers 0 and 3        young      layers 1 and 4        opposites  layers 2 and 5
A fourth block answers "copy" questions straight from the embedding, so damage inside the layers hardly reaches it.

    toy.gguf                the model
    reference.json          36 items, 12 per skill: decides whether a change did harm
    battery-complete.json   12 items, 4 per skill
    battery-blind.json      12 items, 6 on capitals, 6 on young, none on opposites
    battery-large.json      48 items: 24 "copy" items that rarely notice anything, then 24 items on the three skills
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lwkit import engines, gguf_io

BLOCK, WIDTH, LAYERS = 8, 32, 6
SKILLS = {
    'capitals': ('capital city town', 'france:paris spain:madrid italy:rome japan:tokyo egypt:cairo peru:lima '
                 'syria:damascus kenya:nairobi norway:oslo greece:athens poland:warsaw austria:vienna'),
    'young': ('baby child offspring', 'dog:puppy cat:kitten cow:calf horse:foal sheep:lamb goat:kid bear:cub '
              'deer:fawn duck:duckling hen:chick frog:tadpole goose:gosling'),
    'opposites': ('opposite reverse contrary', 'hot:cold big:small up:down fast:slow day:night open:closed '
                  'wet:dry full:empty early:late hard:soft rich:poor brave:afraid'),
}
COPY = 'apple stone river cloud chair bread plane tiger lemon piano train glass ocean wheel knife mouse tower maple coral robot candle ladder helmet basket'.split()


def pairs(skill):
    return [p.split(':') for p in SKILLS[skill][1].split()]


def question(skill, wording, i):
    word, answer = pairs(skill)[i]
    return {'prompt': f'{SKILLS[skill][0].split()[wording]} of {word}', 'expect': answer, 'group': skill}


def skill_of_layer(layer):
    return list(SKILLS)[layer % len(SKILLS)]


def build_model(path, seed=0):
    rng = np.random.default_rng(seed)
    vocab = ['unknown', 'of', 'copy'] + COPY
    for s in SKILLS:
        vocab += SKILLS[s][0].split() + [w for p in pairs(s) for w in p]
    at = {w: i for i, w in enumerate(vocab)}
    E, out = np.zeros((len(vocab), WIDTH)), np.zeros((len(vocab), WIDTH))
    for b, s in enumerate(SKILLS):
        cols = slice(b * BLOCK, (b + 1) * BLOCK)
        for w in SKILLS[s][0].split():
            E[at[w], cols] = rng.normal(0, 0.4, BLOCK)
        for w, _ in pairs(s):
            E[at[w], cols] = rng.normal(0, 2, BLOCK)
    for w in COPY:
        v = rng.normal(0, 1, BLOCK)
        E[at[w], 3 * BLOCK:] = 8 * v / np.linalg.norm(v)
        out[at[w], 3 * BLOCK:] = 12 * v / np.linalg.norm(v)
    tensors = {'token_embd.weight': (E, 'F32')}
    for i in range(LAYERS):
        b = i % len(SKILLS)
        for part, kind in (('attn', 'F32'), ('ffn', 'Q8_0')):
            W = np.zeros((WIDTH, WIDTH))
            W[b * BLOCK:(b + 1) * BLOCK, b * BLOCK:(b + 1) * BLOCK] = rng.normal(0, 2 / np.sqrt(BLOCK), (BLOCK, BLOCK))
            tensors[f'blk.{i}.{part}.weight'] = (W, kind)
    tensors['output.weight'] = (out, 'F32')
    meta = {'toy.vocab': ' '.join(vocab), 'general.name': 'toy three skills'}
    gguf_io.write_gguf(path, tensors, meta)
    # Fit the output rows of each skill (softmax regression) on the final states of its own questions, in its own block.
    e = engines.ToyEngine(path)
    for b, s in enumerate(SKILLS):
        cols = slice(b * BLOCK, (b + 1) * BLOCK)
        X = np.array([e.state(question(s, w, i)['prompt'])[cols] for w in range(3) for i in range(12)])
        Y = np.tile(np.eye(12), (3, 1))
        W = np.zeros((12, BLOCK))
        for _ in range(3000):
            Z = X @ W.T
            P = np.exp(Z - Z.max(1, keepdims=True))
            W += 0.3 * (Y - P / P.sum(1, keepdims=True)).T @ X / len(X)
        for i, (_, answer) in enumerate(pairs(s)):
            out[at[answer], cols] = W[i]
    return gguf_io.write_gguf(path, tensors, meta)


def batteries():
    copies = [{'prompt': f'copy {w}', 'expect': w, 'group': 'copy'} for w in COPY]
    return {
        'reference': [question(s, 0, i) for s in SKILLS for i in range(12)],
        'battery-complete': [question(s, 1, i) for s in SKILLS for i in range(4)],
        'battery-blind': [question(s, 1, i) for s in ('capitals', 'young') for i in range(6)],
        'battery-large': copies + [question(s, 2, i) for s in SKILLS for i in range(8)],
    }


def write_all(folder):
    build_model(os.path.join(folder, 'toy.gguf'))
    for name, items in batteries().items():
        with open(os.path.join(folder, name + '.json'), 'w', encoding='utf-8') as f:
            json.dump(items, f, indent=1)
    return folder


if __name__ == '__main__':
    print('Wrote toy.gguf and the batteries in', write_all(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))))
