"""Tests of the shared kit. No model, no GPU, no root: python lwkit/tests.py"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lwkit import engines, gguf_io, work


class Kit(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.p = engines.make_toy(os.path.join(self.d, 'toy.gguf'))
        self.e = engines.ToyEngine(self.p)
        self.j = os.path.join(self.d, 'run.journal')
        self.qs = [{'prompt': a + ' ' + b} for a in self.e.vocab[:6] for b in self.e.vocab[6:12]]

    def answers(self):
        return [r['text'] for r in work.run(self.e, self.qs)]

    def test_gguf_round_trip(self):
        g = gguf_io.read_gguf(self.p)
        self.assertEqual(len(g['tensors']), 14)
        t = g['tensors']['blk.0.ffn.weight']
        self.assertEqual((t['type'], t['bytes'], t['n']), ('Q8_0', 1088, 1024))
        x = np.random.default_rng(1).normal(0, 1, 64).astype(np.float32)
        self.assertLess(np.abs(x - gguf_io.to_numbers('Q8_0', gguf_io.q8_0(x))).max(), 0.02)
        self.assertEqual(g['meta']['general.name'], 'toy')

    def test_weights_decide_the_answers(self):
        base = self.answers()
        n = 'blk.1.attn.weight'
        with work.Swap(self.e, self.j) as sw:
            sw.put(n, bytes(self.e.tensors()[n]['bytes']))
            self.assertNotEqual(self.answers(), base)
        self.assertEqual(self.answers(), base)
        self.assertFalse(os.path.exists(self.j))

    def test_restore_after_an_error(self):
        n, before = 'blk.2.ffn.weight', self.e.read('blk.2.ffn.weight')
        with self.assertRaises(RuntimeError):
            with work.Swap(self.e, self.j) as sw:
                sw.put(n, b'\x01' * len(before))
                raise RuntimeError('boom')
        self.assertEqual(self.e.read(n), before)
        self.assertIsNone(self.e.held)

    def test_recover_after_a_crash(self):
        n, before = 'blk.3.attn.weight', self.e.read('blk.3.attn.weight')
        sw = work.Swap(self.e, self.j).__enter__()          # never leaves the block: the program "died"
        sw.put(n, b'\x02' * len(before))
        self.e.release()
        with self.assertRaises(work.WorkError):             # a new run refuses to start over a leftover journal
            work.Swap(self.e, self.j).__enter__()
        self.assertEqual(work.recover(self.e, self.j), [n])
        self.assertEqual(self.e.read(n), before)
        self.assertFalse(os.path.exists(self.j))

    def test_a_journal_from_another_load_writes_nothing(self):
        n = 'blk.3.attn.weight'
        sw = work.Swap(self.e, self.j).__enter__()
        sw.put(n, b'\x02' * self.e.tensors()[n]['bytes'])
        again = engines.ToyEngine(self.p)                    # the model was loaded again: its weights are the file's
        again.load = 1
        before = again.read(n)
        self.assertEqual(work.recover(again, self.j), [])
        self.assertEqual(again.read(n), before)
        self.assertFalse(os.path.exists(self.j))

    def test_a_live_edit_made_before_is_kept(self):
        n = 'blk.4.ffn.weight'
        edited = b'\x03' * self.e.tensors()[n]['bytes']
        self.e.write(n, edited)                             # someone edited this tensor before the app started
        with work.Swap(self.e, self.j) as sw:
            sw.put(n, bytes(len(edited)))
        self.assertEqual(self.e.read(n), edited)            # back to the edit, not to the file
        self.assertFalse(os.path.exists(os.path.splitext(self.j)[0] + '.spill'))

    def test_copy_from_another_file_is_exact(self):
        other = engines.make_toy(os.path.join(self.d, 'other.gguf'), seed=5)
        t = gguf_io.read_gguf(other)['tensors']['blk.0.attn.weight']
        with work.Swap(self.e, self.j) as sw:
            sw.copy('blk.0.attn.weight', t['file'], t['pos'])
            self.assertEqual(self.e.read('blk.0.attn.weight'), gguf_io.raw(t))

    def test_one_job_at_a_time(self):
        with work.Swap(self.e, self.j):
            with self.assertRaises(engines.EngineError):
                self.e.hold('someone else')

    def test_statistics(self):
        self.assertEqual(work.mcnemar(0, 0), 1.0)
        self.assertAlmostEqual(work.mcnemar(8, 0), 2 / 2 ** 8)
        a = [{'text': 'x', 'ok': True, 'top': {'x': -0.1, 'y': -2.4}}, {'text': 'y', 'ok': False, 'top': {}}]
        b = [{'text': 'y', 'ok': False, 'top': {'x': -2.4, 'y': -0.1}}, {'text': 'y', 'ok': False, 'top': {}}]
        c = work.compare(a, b)
        self.assertEqual((c['losses'], c['wins'], c['changed']), (1, 0, 1))
        self.assertGreater(c['kl_max'], 1.0)
        self.assertEqual(work.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertTrue(work.right(' Paris.', 'paris'))
        self.assertTrue(work.right('four', ['4', 'four']))


class FakePanel:
    """Stands for the live-weights panel in front of a ToyEngine: same routes, same edit file format (memory XOR file)."""

    def __init__(self, toy, folder):
        self.toy, self.folder, self.edited, self.owner, self.calls = toy, folder, {}, None, []
        self.fail_load = self.during_load = None

    def __call__(self, route, q):
        import json, zipfile, zlib
        self.calls.append(route)
        if route == 'estado':
            return {'pid': 1, 'porta': 0, 'modelo': self.toy.path, 'editados': [{'nome': n, 'notas': []} for n in self.edited]}
        if route == 'tensores':
            return {'tensores': [[n, t['type'], t['dims'], t['bytes'] + (7 if n == 'blk.0.ffn.weight' else 0), 'AB', True, True, n in self.edited,
                                  False if n == 'blk.5.ffn.weight' else None] for n, t in self.toy.info.items()]}
        if route == 'reserva':
            if q.get('soltar'):
                self.owner = None
            elif self.owner:
                return {'erro': 'The weights are in use by someone else.'}
            else:
                self.owner = q['pid']
            return {'ok': True}
        if route == 'restaurar':
            for n in (list(self.edited) if q['t'] == 'tudo' else [q['t']]):
                self.toy.write(n, gguf_io.raw(self.toy.info[n]))
                self.edited.pop(n, None)
            return {'restaurados': 1}
        if route == 'carregar':
            with zipfile.ZipFile(os.path.join(self.folder, 'edicoes', q['nome'] + '.pvz')) as z:
                man = json.loads(z.read('manifesto.json'))
                if man['modelo'] != os.path.basename(self.toy.path):
                    return {'erro': 'another model'}
                for e in man['tensores']:
                    t = self.toy.info[e['nome']]
                    x = zlib.decompress(z.read(e['arquivo']))[:t['bytes']]
                    self.toy.write(e['nome'], np.bitwise_xor(np.frombuffer(x, 'u1'), np.frombuffer(gguf_io.raw(t), 'u1')).tobytes())
                    if self.during_load:
                        self.during_load()
                    if self.fail_load:                                   # written, never listed as edited, and the route fails
                        return {'erro': self.fail_load}
                    self.edited[e['nome']] = True
            return {'tensores': len(man['tensores'])}
        return {'erro': 'not found'}


class ThroughThePanel(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.toy = engines.ToyEngine(engines.make_toy(os.path.join(self.d, 'toy.gguf')))
        self.fake = FakePanel(self.toy, self.d)
        self.e = engines.PanelEngine(folder=self.d, api=self.fake, ask=self.toy.ask)
        self.j = os.path.join(self.d, 'run.journal')
        self.qs = [{'prompt': a + ' ' + b} for a in self.toy.vocab[:6] for b in self.toy.vocab[6:12]]

    def answers(self):
        return [r['text'] for r in work.run(self.e, self.qs)]

    def test_only_usable_tensors_are_offered(self):
        self.assertNotIn('blk.5.ffn.weight', self.e.tensors())          # the panel says editing it has no effect
        self.assertIn('blk.0.ffn.weight', self.e.tensors())

    def test_writes_go_through_the_panel_and_come_back(self):
        base, n = self.answers(), 'blk.1.attn.weight'
        before = self.toy.read(n)
        with work.Swap(self.e, self.j) as sw:
            size = self.e.tensors()[n]['bytes']
            for p in range(0, size, 1000):                              # many small writes, one edit file
                sw.put(n, bytes(min(1000, size - p)), p)
            self.assertEqual(self.toy.read(n), before)                  # nothing sent yet
            self.assertNotEqual(self.answers(), base)                   # asking sends it
            self.assertEqual(self.toy.read(n), bytes(size))
            self.assertEqual(self.fake.calls.count('carregar'), 1)
            self.assertEqual(os.listdir(os.path.join(self.d, 'edicoes')), [])
            sw.restore(n)
            self.assertEqual(self.toy.read(n), before)
            sw.put('blk.0.ffn.weight', b'\x05' * self.e.tensors()['blk.0.ffn.weight']['bytes'])   # the one whose size has padding
            self.assertNotEqual(self.answers(), base)
        self.assertEqual(self.toy.read('blk.0.ffn.weight'), gguf_io.raw(self.toy.info['blk.0.ffn.weight']))
        self.assertEqual((self.fake.edited, self.fake.owner), ({}, None))
        self.assertEqual(self.answers(), base)

    def test_refuses_when_someone_has_edits_on(self):
        self.fake.edited['blk.2.ffn.weight'] = True
        with self.assertRaises(engines.EngineError):
            engines.PanelEngine(folder=self.d, api=self.fake, ask=self.toy.ask)

    def test_recovery_after_the_program_died(self):
        n, before = 'blk.2.attn.weight', self.toy.read('blk.2.attn.weight')
        sw = work.Swap(self.e, self.j).__enter__()                      # dies with the edit on and the journal on disk
        sw.put(n, b'\x07' * len(before))
        self.answers()
        self.fake.owner = None                                          # the panel frees the weights of a dead process
        with self.assertRaises(engines.EngineError):
            engines.PanelEngine(folder=self.d, api=self.fake, ask=self.toy.ask)
        again = engines.PanelEngine(folder=self.d, api=self.fake, ask=self.toy.ask, recover=True)
        self.assertEqual(work.recover(again, self.j), [n])
        self.assertEqual((self.toy.read(n), self.fake.edited, self.fake.owner), (before, {}, None))

    def test_refuses_when_the_weights_are_taken(self):
        self.fake.owner = 999
        with self.assertRaises(engines.EngineError):
            work.Swap(self.e, self.j).__enter__()

    def test_an_error_in_the_middle_restores_through_the_panel(self):
        n, before = 'blk.3.attn.weight', self.toy.read('blk.3.attn.weight')
        with self.assertRaises(RuntimeError):
            with work.Swap(self.e, self.j) as sw:
                sw.put(n, b'\x01' * len(before))
                self.answers()
                raise RuntimeError('boom')
        self.assertEqual((self.toy.read(n), self.fake.edited, self.fake.owner), (before, {}, None))

    def test_a_load_that_fails_half_way_is_put_back(self):
        n = 'blk.1.attn.weight'
        before = self.toy.read(n)
        self.fake.fail_load = 'falhou no meio'
        with self.assertRaises(engines.EngineError):
            with work.Swap(self.e, self.j) as sw:
                sw.put(n, bytes(self.e.tensors()[n]['bytes']))
                self.answers()
        self.assertEqual(self.toy.read(n), before)                      # the panel never listed it, the engine put it back anyway
        self.assertEqual(self.fake.edited, {})
        self.assertIn('restaurar', self.fake.calls)

    def test_a_stop_request_during_a_load_waits_for_the_load(self):
        import signal
        n = 'blk.1.attn.weight'
        before, seen = self.toy.read(n), []
        old = signal.signal(signal.SIGINT, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        self.fake.during_load = lambda: (signal.raise_signal(signal.SIGINT), seen.append(len(self.fake.edited)))
        try:
            with self.assertRaises(KeyboardInterrupt):
                with work.Swap(self.e, self.j) as sw:
                    sw.put(n, bytes(self.e.tensors()[n]['bytes']))
                    self.answers()
        finally:
            signal.signal(signal.SIGINT, old)
        self.assertEqual(seen, [0])                                     # the load went on to its end after the request
        self.assertEqual(self.toy.read(n), before)                      # and the way out put the weights back
        self.assertEqual(self.fake.edited, {})
        self.assertFalse(os.path.exists(self.j))


if __name__ == '__main__':
    unittest.main(verbosity=1)
