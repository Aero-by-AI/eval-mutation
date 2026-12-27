"""Tests of eval-mutation. No model, no GPU, no root: python tests.py"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, 'examples')]
import eval_mutation as em
import make_example as ex
from lwkit import engines, gguf_io, work


def everything(engine):
    return {n: engine.read(n) for n in engine.tensors()}


def by_class(rep, name):
    return [m for m in rep['mutants'] if m['class'] == name]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.d, True)
        ex.write_all(cls.d)
        cls.sets = ex.batteries()
        cls.ref = cls.sets['reference']

    def setUp(self):
        self.e = engines.ToyEngine(self.path('toy.gguf'))
        self.j = self.path('run.journal')

    def path(self, name):
        return os.path.join(self.d, name)

    def go(self, battery='battery-complete', engine=None, **kw):
        items = self.sets[battery] if isinstance(battery, str) else battery
        return em.run_mutation(engine or self.e, items, self.ref, self.j, **kw)


class TheToy(Base):
    """The plant is measured here, not assumed."""

    def test_skills_live_in_their_own_layers(self):
        for items in self.sets.values():
            self.assertEqual(work.accuracy(work.run(self.e, items)), 1.0)
        clean = work.run(self.e, self.ref)
        with work.Swap(self.e, self.j) as sw:
            for skill in ex.SKILLS:
                names = [n for n in self.e.layers() if ex.skill_of_layer(em.diff.layer_of(n)) == skill]
                for n in names:
                    sw.put(n, bytes(self.e.tensors()[n]['bytes']))
                broken = [it['group'] for it, m in zip(self.ref, em.moves(clean, work.run(self.e, self.ref))) if m == 1]
                for n in names:
                    sw.restore(n)
                self.assertGreaterEqual(len(broken), 6)
                self.assertEqual(set(broken), {skill})


class Run(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.engine = engines.ToyEngine(os.path.join(cls.d, 'toy.gguf'))
        cls.before = everything(cls.engine)
        j = os.path.join(cls.d, 'class.journal')
        cls.full = em.run_mutation(cls.engine, cls.sets['battery-complete'], cls.ref, j)
        cls.blind = em.run_mutation(cls.engine, cls.sets['battery-blind'], cls.ref, j)

    def test_bytes_are_the_same_after_the_run(self):
        self.assertEqual(everything(self.engine), self.before)
        self.assertIsNone(self.engine.held)
        self.assertFalse(os.path.exists(os.path.join(self.d, 'class.journal')))

    def test_complete_battery_beats_the_blind_one_on_the_same_mutants(self):
        self.assertGreaterEqual(self.full['score']['degraded'], 20)
        self.assertEqual(self.full['score']['degraded'], self.blind['score']['degraded'])
        self.assertGreater(self.full['score']['score'], self.blind['score']['score'])

    def test_blind_spot_is_named_and_sits_in_the_third_skill(self):
        spot = self.blind['groups'][0]
        self.assertEqual((spot['group'], spot['battery_items']), ('opposites', 0))
        self.assertGreater(spot['broken_when_missed'], sum(g['broken_when_missed'] for g in self.blind['groups'][1:]))
        self.assertIn('silent: opposites', em.run_text(self.blind))
        # Noise reaches every row of a matrix, so it leaks into the other skills. These two families stay inside the block.
        r = self.go('battery-blind', families=['zero', 'precision'])
        missed = [ex.skill_of_layer(m['layer']) for m in by_class(r, em.MISSED)]
        caught = [ex.skill_of_layer(m['layer']) for m in by_class(r, em.CAUGHT)]
        self.assertGreater(missed.count('opposites') / len(missed), 0.6)
        self.assertEqual(caught.count('opposites'), 0)

    def test_counts_and_splits_add_up(self):
        r = self.full
        self.assertEqual(sum(r['classes'].values()), len(r['mutants']))
        self.assertEqual(r['score']['degraded'], r['classes'][em.CAUGHT] + r['classes'][em.MISSED])
        for parts in (r['severity'].values(), r['halves'], *r['by'].values()):
            self.assertEqual(sum(p['degraded'] for p in parts), r['score']['degraded'])
            self.assertEqual(sum(p['caught'] for p in parts), r['score']['caught'])
        half = {}
        for m in r['mutants']:
            half.setdefault(m['tensor'], set()).add(m['half'])
        self.assertTrue(all(len(h) == 1 for h in half.values()))
        for m, row in zip([r['mutants'][i] for i in r['kill_matrix']['mutants']], r['kill_matrix']['rows']):
            self.assertEqual(row, [int(v == 1) for v in m['battery_moves']])

    def test_controls_are_random_batteries_of_the_same_size(self):
        c = self.full['controls']
        self.assertEqual((len(c), {len(x['items']) for x in c}), (20, {12}))
        self.assertGreater(len({x['score'] for x in c}), 1)
        self.assertIn('random batteries of the same size', em.run_text(self.full))
        # recomputed by hand for one of them
        rows = [m['reference_moves'] for m in self.full['mutants'] if m['class'] in (em.CAUGHT, em.MISSED)]
        self.assertAlmostEqual(c[0]['score'], np.mean([sum(r[i] for i in c[0]['items']) >= 1 for r in rows]))

    def test_no_op_controls_are_silent(self):
        kinds = [n['kind'] for n in self.full['calibration']['noops']]
        self.assertEqual((kinds.count('untouched'), kinds.count('identical bytes written')), (2, 2))
        self.assertEqual(self.full['calibration']['false_alarm_rate_used'], 0)
        self.assertEqual(self.full['calibration']['alarm_drop_used'], 1)

    def test_same_seed_same_report(self):
        again = em.run_mutation(self.engine, self.sets['battery-blind'], self.ref, self.j)
        self.assertEqual(json.dumps(again), json.dumps(self.blind))

    def test_catastrophic_is_kept_apart(self):
        r = self.go(families=['zero'], targets=['token_embd.weight', 'blk.*'])
        worst = [m for m in r['mutants'] if m['tensor'] == 'token_embd.weight'][0]
        self.assertEqual((worst['severity'], worst['class']), ('catastrophic', em.CAUGHT))
        self.assertGreaterEqual(r['severity']['catastrophic']['degraded'], 1)
        self.assertGreaterEqual(r['severity']['subtle']['degraded'], 1)


class Mutants(Base):
    def test_change_too_small_for_the_storage_type_is_vanished(self):
        r = self.go(families=['noise'], levels={'noise': [1e-6]}, targets=['blk.*.ffn.weight'])
        self.assertEqual(r['classes'][em.VANISHED], len(r['mutants']))
        self.assertEqual(r['score']['degraded'], 0)
        self.assertEqual(r['verdict'], 'not enough degrading mutants to judge')

    def test_reencoding_alone_is_never_a_change(self):
        a = np.zeros(2, gguf_io.Q8)             # blocks whose largest number is not 127: encoding them again moves bytes
        a['d'], a['q'][:, :3] = 0.5, [100, -7, 3]
        old = a.tobytes()
        x = gguf_io.to_numbers('Q8_0', old)
        self.assertNotEqual(gguf_io.to_bytes('Q8_0', x), old)
        self.assertEqual(em.encode_change('Q8_0', old, x, x), old)
        y = x.copy()
        y[40] = 20
        new = em.encode_change('Q8_0', old, x, y)
        self.assertEqual(new[:34], old[:34])
        self.assertNotEqual(new[34:], old[34:])

    def test_each_family_does_what_it_says(self):
        q8, f32 = 'blk.0.ffn.weight', 'blk.0.attn.weight'

        def damaged(name, family, level):
            with work.Swap(self.e, self.j) as sw:
                em.apply_mutant(self.e, sw, {'tensor': name, 'family': family, 'level': level, 'seed': 0})
                return self.e.read(name)
        for n in (q8, f32):
            old, kind = self.e.read(n), self.e.tensors()[n]['type']
            x = gguf_io.to_numbers(kind, old)
            self.assertFalse(any(damaged(n, 'zero', 0)))
            flips = np.frombuffer(damaged(n, 'bitflip', 16), 'u1') ^ np.frombuffer(old, 'u1')
            self.assertEqual(int(np.unpackbits(flips).sum()), 16)
            noise = gguf_io.to_numbers(kind, damaged(n, 'noise', 0.3)) - x
            self.assertAlmostEqual(noise.std() / x.std(), 0.3, delta=0.03)
            grid = gguf_io.to_numbers(kind, damaged(n, 'precision', 3)).reshape(-1, 32)
            self.assertLessEqual(max(len(np.unique(row)) for row in grid), 7)
            self.assertEqual(self.e.read(n), old)

    def test_working_in_chunks_changes_nothing(self):
        def run():
            out = []
            with work.Swap(self.e, self.j) as sw:
                for n in ('blk.0.ffn.weight', 'blk.0.attn.weight'):
                    for f, lv in (('zero', 0), ('noise', 0.3), ('precision', 4)):
                        em.apply_mutant(self.e, sw, {'tensor': n, 'family': f, 'level': lv, 'seed': 0})
                        out.append(self.e.read(n))
                        em.put_back(self.e, sw, n)
            return out
        whole = run()
        with mock.patch.object(em, 'CHUNK', 34 * 4 * 4):
            pieces = run()
        self.assertEqual(whole, pieces)

    def test_plan_skips_types_it_cannot_write_and_spreads_the_rest(self):
        t = {f'blk.{i}.{k}.weight': {'type': 'Q4_K' if k == 'ffn' else 'Q8_0', 'bytes': 1} for i in range(10) for k in ('attn', 'ffn')}
        t['output.weight'] = {'type': 'F32', 'bytes': 1}
        ms, skipped = em.plan(t, max_mutants=40)
        self.assertEqual({(s['family'], s['type'], s['combinations']) for s in skipped}, {('noise', 'Q4_K', 30), ('precision', 'Q4_K', 30)})
        self.assertFalse([m for m in ms if m['type'] == 'Q4_K' and m['family'] in ('noise', 'precision')])
        per_layer = [sum(m['layer'] == i for m in ms) for i in range(10)]
        self.assertEqual((sum(per_layer), min(per_layer) >= 3, max(per_layer) <= 5), (40, True, True))
        self.assertEqual({m['family'] for m in ms}, set(em.FAMILIES))
        self.assertEqual(ms, em.plan(t, max_mutants=40)[0])

    def test_bad_input_is_refused_before_any_write(self):
        before = everything(self.e)
        for kw in ({'levels': {'precision': [1]}}, {'families': ['nope']}, {'targets': ['nothing*']}, {'battery': [{'prompt': 'hot'}]}):
            with self.assertRaises(em.AppError):
                self.go(**kw)
        self.assertEqual(everything(self.e), before)


class Shaky(engines.ToyEngine):
    """Answers one chosen question wrongly every other time, as an engine that is not deterministic would."""
    bad, seen = None, 0

    def ask(self, prompt):
        r = super().ask(prompt)
        if prompt == self.bad:
            self.seen += 1
            if self.seen % 2 == 0:
                r['text'] = '?'
        return r


class Safety(Base):
    def test_restore_after_an_exception(self):
        before = everything(self.e)
        real, calls = self.e.ask, [0]

        def ask(prompt):
            calls[0] += 1
            if calls[0] == 300:                 # past the no-op runs: a mutant is in place
                self.assertNotEqual(everything(self.e), before)
                raise RuntimeError('engine went away')
            return real(prompt)
        self.e.ask = ask
        with self.assertRaises(RuntimeError):
            self.go(families=['zero'])
        self.assertEqual(everything(self.e), before)
        self.assertIsNone(self.e.held)
        self.assertFalse(os.path.exists(self.j))

    def test_a_stop_request_puts_the_weights_back_and_keeps_what_was_measured(self):
        before, ck = everything(self.e), self.path('stop.partial.json')
        real, calls = self.e.ask, [0]

        def ask(prompt):
            calls[0] += 1
            if calls[0] == 300:
                raise SystemExit(143)            # what the handler of the stop signal does
            return real(prompt)
        self.e.ask = ask
        with self.assertRaises(SystemExit):
            self.go(families=['zero'], checkpoint=ck)
        self.assertEqual(everything(self.e), before)
        self.assertIsNone(self.e.held)
        self.assertTrue(os.path.exists(ck))

    def test_a_write_the_engine_did_not_keep_stops_the_run(self):
        real, before = self.e.write, everything(self.e)
        self.e.write = lambda name, data, start=0: None if not any(data) else real(name, data, start)
        with self.assertRaisesRegex(em.AppError, 'did not keep'):
            self.go(families=['zero'])
        self.assertEqual(everything(self.e), before)

    def test_false_alarms_raise_the_threshold(self):
        e = Shaky(self.path('toy.gguf'))
        e.bad = self.sets['battery-complete'][0]['prompt']
        r = self.go(engine=e, families=['zero'])
        c = r['calibration']
        self.assertEqual((c['false_alarm_rate_asked'], c['alarm_drop_used'], c['false_alarm_rate_used']), (0.5, 2, 0))
        self.assertIn('needs a drop of 2 items', em.run_text(r))
        self.assertEqual(self.go(engine=Shaky(self.path('toy.gguf')), families=['zero'])['calibration']['alarm_drop_used'], 1)


class Continue(Base):
    """A run that died keeps what it measured, and the same call finishes it."""

    def dying(self, at):
        real, calls = self.e.ask, [0]

        def ask(prompt):
            calls[0] += 1
            if calls[0] == at:
                raise RuntimeError('machine went down')
            return real(prompt)
        self.e.ask = ask
        return real, calls

    def test_a_run_that_died_continues_where_it_stopped(self):
        whole = self.go(families=['zero', 'noise'], max_mutants=30)
        ck, before = self.path('run.partial.json'), everything(self.e)
        real, calls = self.dying(1200)
        with self.assertRaises(RuntimeError):
            self.go(families=['zero', 'noise'], max_mutants=30, checkpoint=ck)
        with open(ck, encoding='utf-8') as f:
            kept = len(json.load(f)['mutants'])
        self.assertTrue(0 < kept < 30)
        self.assertEqual(everything(self.e), before)
        self.e.ask, said = real, []
        calls[0] = 0
        counted = self.dying(10 ** 9)[1]
        again = self.go(families=['zero', 'noise'], max_mutants=30, checkpoint=ck, progress=said.append)
        self.assertIn(f'Continuing: {kept} of 30', ' '.join(said))
        self.assertLess(counted[0], 1200)                               # the measured ones were not asked again
        self.assertEqual([m['class'] for m in again['mutants']], [m['class'] for m in whole['mutants']])
        self.assertEqual((again['score'], again['classes'], again['calibration']), (whole['score'], whole['classes'], whole['calibration']))
        self.assertEqual(everything(self.e), before)

    def test_a_checkpoint_of_another_plan_is_not_used(self):
        ck = self.path('other.partial.json')
        real, _ = self.dying(1200)
        with self.assertRaises(RuntimeError):
            self.go(families=['zero', 'noise'], max_mutants=30, checkpoint=ck)
        self.e.ask, said = real, []
        self.go(families=['zero'], max_mutants=12, checkpoint=ck, progress=said.append)
        self.assertNotIn('Continuing', ' '.join(said))

    def test_skipped_tensors_are_never_touched_and_the_saved_part_still_counts(self):
        ck = self.path('skip.partial.json')
        real, _ = self.dying(1200)
        with self.assertRaises(RuntimeError):
            self.go(families=['zero', 'noise'], max_mutants=30, checkpoint=ck)
        with open(ck, encoding='utf-8') as f:
            kept = json.load(f)['mutants']
        self.e.ask = real
        plan = em.plan(self.e.tensors(), ['zero', 'noise'], None, None, 30, (0,))[0]
        target = plan[len(kept) + 1]['tensor']                           # a tensor of a mutant not measured yet
        touched, write = [], self.e.write
        self.e.write = lambda name, data, start=0: (touched.append(name), write(name, data, start))[1]
        rep = self.go(families=['zero', 'noise'], max_mutants=30, checkpoint=ck, skip=[target])
        self.assertNotIn(target, touched)
        gone = {m['id'] for m in rep['left_out']}
        self.assertTrue(gone and all(m['tensor'] == target for m in rep['left_out']))
        self.assertTrue(gone.isdisjoint(m['id'] for m in kept))          # what was measured before stays in
        self.assertEqual(len(rep['mutants']) + len(gone), 30)
        self.assertEqual(sum(rep['classes'].values()), len(rep['mutants']))
        self.assertIn('left out', ' '.join(em.run_notes(rep)))

    def test_rest_happens_between_mutants_with_the_weights_back(self):
        before, rests = everything(self.e), []

        def sleep(seconds):
            rests.append(seconds)
            self.assertEqual(everything(self.e), before)                # nothing is edited while it rests
        with mock.patch.object(em.time, 'sleep', sleep):
            rep = self.go(families=['zero'], max_mutants=12, pace=(1e-9, 7))
        self.assertEqual(rests, [7] * 11)                               # after every mutant but the last
        self.assertEqual(len(rep['mutants']), 12)

    def test_command_line_keeps_and_then_removes_the_checkpoint(self):
        out = self.path('cli.json')
        args = ['run', '--engine', 'toy:' + self.path('toy.gguf'), '--battery', self.path('battery-blind.json'),
                '--reference', self.path('reference.json'), '--families', 'zero', '--max-mutants', '10', '--out', out, '--pace', '500,1']
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(em.main(args), 0)
            self.assertNotEqual(em.main(args[:-1] + ['5']), 0)          # --pace needs two numbers
        self.assertTrue(os.path.exists(out))
        self.assertFalse(os.path.exists(self.path('cli.partial.json')))


class Distill(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        e = engines.ToyEngine(os.path.join(cls.d, 'toy.gguf'))
        cls.rep = em.run_mutation(e, cls.sets['battery-large'], cls.ref, os.path.join(cls.d, 'd.journal'))

    def test_the_plant_a_minority_of_items_does_the_catching(self):
        kills = np.array(self.rep['kill_matrix']['rows']).sum(0)
        self.assertLess(kills[:24].sum(), 0.15 * kills.sum())        # the 24 "copy" items hardly notice anything

    def test_chosen_items_beat_random_subsets_on_mutants_they_never_saw(self):
        d = em.distill(self.rep, 6)
        self.assertGreater(d['held_out']['chosen'], d['held_out']['random_mean'] + 0.2)
        self.assertTrue(all(i >= 24 for i in d['chosen']))
        tensor = {m['id']: m['tensor'] for m in self.rep['mutants']}
        a, b = ({tensor[i] for i in d[k]} for k in ('selection_mutants', 'held_out_mutants'))
        self.assertFalse(a & b)
        self.assertEqual(em.distill(self.rep, 48)['held_out']['chosen'], d['held_out']['full'])

    def test_greedy_rule(self):
        net = np.array([[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]])
        ok = [True] * 4
        self.assertEqual(em.choose(net, 3, 1, ok), [1, 0, 3])       # tie between 1 and 2, then between 0 and 3: lowest index
        self.assertEqual(em.choose(net, 4, 1, ok), [1, 0, 3, 2])    # all caught: the last pick opens a second round
        self.assertEqual(em.choose(net[:2], 2, 2, ok), [1, 2])      # an alarm that needs two items gets two that add up

    def text(self, path):
        with open(path, encoding='utf-8') as f:
            return f.read()

    def load(self, path):
        return json.loads(self.text(path))

    def test_command_line_end_to_end(self):
        p = self.path

        def cli(*args):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                code = em.main(list(args))
            return code, out.getvalue()
        run = ['run', '--engine', 'toy:' + p('toy.gguf'), '--battery', p('battery-large.json'), '--reference', p('reference.json'),
               '--max-mutants', '60', '--levels', 'noise=0.5,1', 'bitflip=64', '--out', p('r.json'), '--html', p('r.html')]
        code, text = cli(*run)
        self.assertEqual(code, 0, text)
        code, text = cli('distill', '--from', p('r.json'), '--size', '5', '--write', p('smoke.json'), '--out', p('d.json'), '--html', p('d.html'))
        self.assertEqual(code, 0, text)
        self.assertIn('held-out half', text)
        smoke, d = work.load_battery(p('smoke.json')), self.load(p('d.json'))
        self.assertEqual(smoke, [self.sets['battery-large'][i] for i in d['chosen']])
        self.assertIn('Search: selection half', self.text(p('d.html')))
        # a run that died: the next one refuses to start, restore puts the bytes back
        e = engines.ToyEngine(p('toy.gguf'))
        sw = work.Swap(e, p('r.journal')).__enter__()
        before = everything(e)
        sw.put('blk.0.attn.weight', b'\1' * 8)
        e.release()
        code, text = cli(*run)
        self.assertEqual((code, 'restore' in text), (2, True))
        with mock.patch.object(em, 'open_engine', return_value=e):  # the same loaded model, as a live engine would be
            code, text = cli('restore', '--engine', 'toy:' + p('toy.gguf'), '--journal', p('r.journal'))
        self.assertEqual((code, text.strip()), (0, 'Restored and checked 1 tensors.'))
        self.assertEqual(everything(e), before)
        self.assertFalse(os.path.exists(p('r.journal')))


if __name__ == '__main__':
    unittest.main(verbosity=1)
