"""Integration checks with fixed strings, not natural-language quality trials."""
import ast
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import unittest
from core import Codec, EOS, START, Parent, advance, parent_keys, ALPHABET
from representations import JamoCodec, IntegerCodec
from controls import FixedConditional
from serialization import freeze, reload
from core import Model, Program, Store
import json
import importlib.util


class IntegrationChecks(unittest.TestCase):
    def setUp(self):
        # Exact fixture documents include multiple words and non-Han events.
        self.docs = [('a', list(map(ord, '가나 다라 마바!')) + [EOS]),
                     ('b', list(map(ord, '나다 라마 바가?')) + [EOS])]

    def test_lexical_prior_matches_previous_implementation(self):
        source = Path('D:/글림파일들/_glim_field_compiled_natural_prepared_20261012/parent_source.py')
        wanted = {'word', 'state_active', 'state_key', 'advance', 'scalar'}
        body = [node for node in ast.parse(source.read_text(encoding='utf-8')).body
                if isinstance(node, ast.FunctionDef) and node.name in wanted]
        self.assertEqual(len(body), len(wanted))
        class Encoder:
            def encode_syllable(self, ch):
                return format(ord(ch) - 0xAC00, '058b')
        ns = {'enc': Encoder(), 'lru_cache': lru_cache, 'EOS': EOS, 'START': START,
              'LAYERS': list(Parent.alphas.items()), 'UNIFORM': 1 / ALPHABET}
        exec(compile(ast.Module(body=body, type_ignores=[]), str(source), 'exec'), ns)
        tables = {name: defaultdict(Counter) for name in Parent.alphas}
        for _, ys in self.docs:
            h = (START, START, (), ())
            for y in ys:
                for name in tables:
                    if name in ('u', 'RECENT') and not ns['state_active'](h):
                        continue
                    tables[name][ns['state_key'](h, name)][y] += 1
                h = ns['advance'](h, y)
        tables = {name: {k: (dict(c), sum(c.values())) for k, c in groups.items()}
                  for name, groups in tables.items()}
        parent = Parent(self.docs)
        for _, ys in self.docs:
            old = new = (START, START, (), ())
            for y in ys:
                for target in (y, EOS, ord('힣'), ord('x')):
                    self.assertAlmostEqual(parent.probability(new, target), ns['scalar'](tables, old, target), places=14)
                old, new = ns['advance'](old, y), advance(new, y)

    def test_complete_han_representation_bijections(self):
        for codec in (JamoCodec(), IntegerCodec()):
            values = {codec.observation(y) for y in range(0xAC00, 0xD7A4)}
            self.assertEqual(len(values), 11172)
            self.assertTrue(all(v < 1 << codec.width for v in values))

    def test_fixed_joint_han_mass_and_nonhan(self):
        control = FixedConditional(self.docs)
        h = advance((START, START, (), ()), ord('가'))
        before = sum(control.parent.probability(h, y) for y in range(0xAC00, 0xD7A4))
        after = sum(control.probability(h, y) for y in range(0xAC00, 0xD7A4))
        self.assertAlmostEqual(before, after, places=11)
        for y in (32, ord('x'), EOS):
            self.assertEqual(control.probability(h, y), control.parent.probability(h, y))

    def test_model_reload_preserves_whole_predictions(self):
        for codec in (Codec(list(range(11172))), JamoCodec(), IntegerCodec()):
            program = Program(2, (Store(0, 1, 0, 1),), 1, codec.width)
            before = Model(program, self.docs, codec)
            payload = json.loads(json.dumps(freeze(before)))
            after = reload(payload)
            self.assertEqual(before.score(self.docs), after.score(self.docs))
            for state in range(2):
                h = (START, START, (), ())
                for y in (0, 32, 0xAC00, 0xD7A3, EOS):
                    self.assertEqual(before.probability(state, h, y), after.probability(state, h, y))

    def test_physical_codec_and_fixed_control_match_original_routes(self):
        folder = Path('D:/글림파일들/_glim_field_compiled_natural_prepared_20261012')
        book = json.loads((folder / 'CODEC_INPUT.json').read_text(encoding='utf-8'))
        native = Codec(book['native58'])
        self.assertEqual(len({native.observation(y) for y in range(0xAC00, 0xD7A4)}), 11172)
        spec = importlib.util.spec_from_file_location('prior_legal_route_reference', folder / 'routes.py')
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        field = reference.FieldCodec(book)
        counts = [Counter() for _ in range(28)]
        for _, ys in self.docs:
            h = (START, START, (), ())
            for y in ys:
                if h[2] and field.source(h[1]) is not None and field.source(y) is not None:
                    counts[field.source(h[1])][y] += 1
                h = advance(h, y)
        old = reference.LegalRoutes(field, counts)
        current = FixedConditional(self.docs)
        h = advance((START, START, (), ()), ord('가'))
        ps = {y: current.parent.probability(h, y) for y in range(0xAC00, 0xD7A4)}
        mh = sum(ps.values())
        for target in (ord('가'), ord('나'), ord('힣')):
            c, v, _ = field.fields[target - 0xAC00]
            mc = sum(p for y, p in ps.items() if field.fields[y - 0xAC00][0] == c)
            mcv = sum(p for y, p in ps.items() if field.fields[y - 0xAC00][:2] == (c, v))
            route = old.evaluate(target, (ps[target], mh, mc, mcv))[field.source(h[1]) + 1]
            self.assertAlmostEqual(current.probability(h, target), .5 * ps[target] + .5 * route, places=12)


if __name__ == '__main__':
    unittest.main()
