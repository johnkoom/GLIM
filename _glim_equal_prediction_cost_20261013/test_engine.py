"""Same-law checks; no natural document scoring or new model research fits."""
from pathlib import Path
import json
import sys
import unittest

OLD = Path('D:/글림파일들/_glim_joint_logic_campaign_prepared_20261012')
sys.path.insert(0, str(OLD))
from controls import FixedConditional
from serialization import parent_payload
from core import EOS, START, advance
from engine import Encoding, FrozenLM


class SameLaw(unittest.TestCase):
    def setUp(self):
        source = Path('D:/글림파일들/_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json')
        self.codes = json.loads(source.read_text(encoding='utf-8'))['native58']
        self.docs = [('x', [0xAC00+t for t in range(28)] + [32, 0xB098, 32, 0xC0AC, EOS]),
                     ('y', [0xB098+t for t in range(28)] + [33, 32, 0xB2E4, 32, 0xB77C, EOS])]
        self.reference = FixedConditional(self.docs)
        self.frozen = {'parent': parent_payload(self.reference.parent), 'tau': 64,
                       'conditional_counts': [sorted(c.items()) for c in self.reference.counts]}

    def test_complete_field_identity_and_bijection(self):
        for kind in ('GLIM', 'PACKED_JAMO', 'INTEGER'):
            encoding = Encoding(kind, self.codes if kind == 'GLIM' else None)
            self.assertEqual(len(set(encoding.table)), 11172)
            components = [set() for _ in range(3)]
            for x in encoding.table:
                for i, field in enumerate(encoding.fields(x)):
                    components[i].add(field)
            self.assertEqual(list(map(len, components)), [19, 21, 28])

    def test_full_document_probability_and_reload(self):
        original = []
        for _, ys in self.docs:
            h = (START, START, (), ())
            ps = []
            for y in ys:
                ps.append(self.reference.probability(h, y))
                h = advance(h, y)
            original.append(ps)
        for kind in ('GLIM', 'PACKED_JAMO', 'INTEGER'):
            encoding = Encoding(kind, self.codes if kind == 'GLIM' else None)
            model = FrozenLM.compile(self.frozen, encoding)
            restored = FrozenLM.reload(model.serialize())
            for current in (model, restored):
                ps = current.predict(current.encode_documents(self.docs))
                for (_, actual), expected in zip(ps, original):
                    self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
