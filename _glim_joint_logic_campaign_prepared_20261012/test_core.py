"""Implementation verification only. No corpus access or quality experiment."""
import math
import unittest
from core import (ALPHABET, EOS, OBS_WIDTH, Codec, Model, Parent, Program,
                  Store, advance, joint_edits, objective, trace, scheduled_edits, learn)
from unittest.mock import patch


class CoreChecks(unittest.TestCase):
    def setUp(self):
        # Explicit synthetic reversible encoder; not the GLIM physical codec.
        self.codec = Codec(list(range(11172)))
        self.docs = [('a', [0xAC01, 32, 0xAC02, EOS]),
                     ('b', [0xAC03, 33, 0xAC04, EOS])]

    def test_prediction_precedes_write_and_long_hold(self):
        p = Program(1, (Store(0, 1 << 58, 0, 0),), 1)
        ys = [0xAC01, 32, 33, 0xAC02, EOS]
        self.assertEqual([s for s, _ in trace(p, ys, self.codec)], [0, 1, 1, 1, 0])
        self.assertEqual([s for s, _ in trace(p, ys, self.codec, reset=True)], [0]*5)
        self.assertEqual([s for s, _ in trace(p, ys, self.codec, one_step=True)], [0, 1, 0, 0, 0])

    def test_synchronous_prior_state_literals(self):
        # target1 must observe OLD target0, not the earlier assignment.
        p = Program(2, (Store(0, 1, 0, 0), Store(1, 1 << OBS_WIDTH, 0, 0)), 3)
        self.assertEqual(p.write(0, 1), 1)
        self.assertEqual(p.write(1, 1), 3)
        with self.assertRaises(ValueError):
            Program(1, (Store(0, 1, 1, 0),), 1).validate()

    def test_birth_activates_read(self):
        edits = list(joint_edits(Program(2), [0, 1]))
        self.assertTrue(edits)
        self.assertTrue(all(p.read_mask & (1 << p.stores[0].target) for p in edits))
        self.assertEqual({p.stores[0].target for p in edits[:2]}, {0, 1})
        self.assertTrue(any((p.stores[0].ones | p.stores[0].zeros) >> OBS_WIDTH for p in edits))
        refinements = list(joint_edits(Program(2, (Store(0, 1, 0, 0),), 1), [0, 1]))
        self.assertTrue(any(p.stores and (p.stores[0].ones | p.stores[0].zeros).bit_count() == 2
                            for p in refinements))

    def test_full_legal_distribution_normalization(self):
        p = Program(1, (Store(0, 1 << 58, 0, 0),), 1)
        model = Model(p, self.docs, self.codec)
        history = (0x110001, 0x110001, (), ())
        # Every symbol not in empirical supports has the same probability here.
        # Count the whole legal Unicode+EOS alphabet analytically, not a subset.
        support = {y for _, ys in self.docs for y in ys}
        for state in [0, 1]:
            unseen = model.probability(state, history, 65)
            total = math.fsum(model.probability(state, history, y) for y in support)
            total += (ALPHABET - len(support)) * unseen
            self.assertAlmostEqual(total, 1, places=12)
            self.assertEqual(model.probability(state, history, 0xD800), 0)

    def test_complete_document_exclusion(self):
        p = Program(1, (Store(0, 1 << 58, 0, 0),), 1)
        loss = objective(p, self.docs, self.codec)
        independent = p.description_bits()
        for i, doc in enumerate(self.docs):
            other = [d for j, d in enumerate(self.docs) if i != j]
            independent += Model(p, other, self.codec).score([doc])[0]['bits']
        self.assertAlmostEqual(loss, independent, places=12)
        with self.assertRaises(ValueError):
            objective(p, [('bad', [65])], self.codec)

    def test_write_changes_only_future_predictions(self):
        rule = Store(0, 1 << 58, 0, 0)
        model = Model(Program(1, (rule,), 1), self.docs, self.codec)
        history = (0x110001, 0x110001, (), ())
        first = 0xAC01
        old_state = 0
        # Choice of future Write cannot change the already-issued probability.
        issued = model.probability(old_state, history, first)
        new_state = model.program.write(old_state, self.codec.observation(first))
        self.assertEqual(issued, model.probability(old_state, history, first))
        future_history = advance(history, first)
        self.assertNotEqual(model.probability(new_state, future_history, 32),
                            model.probability(0, future_history, 32))

    def test_scheduled_compound_birth_and_round_budget(self):
        first = list(scheduled_edits(Program(3), [0, 1, 2, 3, 4], 24, 7, lambda: None))
        second = list(scheduled_edits(Program(3), [0, 1, 2, 3, 4], 24, 7, lambda: None))
        self.assertEqual(first, second)
        self.assertEqual(len(first), 24)
        self.assertTrue(any((p.stores[0].ones | p.stores[0].zeros).bit_count() >= 2 for p in first))
        # Mock only expensive objective to check allocation/control flow.
        class Evaluator:
            def __init__(self, *args): pass
            def evaluate(self, program, *args): return 100 - program.read_mask.bit_count()
        rows = []
        with patch('core.SelectionObjective', Evaluator):
            _, info = learn(self.docs, self.codec, [0, 1, 2], width=3,
                            rounds=3, candidate_cap=12, seconds=5, progress=rows.append)
        self.assertEqual(info['evaluations'], 12)
        self.assertEqual({r['round'] for r in rows if 'evaluation' in r}, {0, 1, 2})


if __name__ == '__main__':
    unittest.main()
