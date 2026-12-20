import io
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout

from experiments.prompt.runner import Grammar, grade, messages, run


class Chars:
    eos_token_id = 0

    def encode(self,x,**kwargs):
        return list(map(ord,x))

    def decode(self,x):
        return ''.join(map(chr,x))


class PromptTests(unittest.TestCase):
    def test_prefix(self):
        g = Grammar(Chars(),['P1','P12','P3'],True,0,64)
        def allows(s):
            return set(map(chr,g.allowed(tuple(map(ord,s)))))
        self.assertEqual(allows('["P1'),{'2','"'})
        self.assertEqual(allows('["P1","P1'),{'2'})
        self.assertEqual(allows('["NONE"'),{']'})
        self.assertEqual(allows('["P12","P1","P3"]'),{chr(0)})

    def test_scores(self):
        r = dict(codes=['P1','P2'],strategy='path_single',positive=True,target='P2')
        self.assertEqual(grade(r,'V0','P1 or P2')['hit'],0)
        self.assertEqual(grade(r,'V2','P2 text')['strict'],0)
        self.assertEqual(grade(r,'V3','["P2"]')['strict_success'],1)
        self.assertEqual(grade(r,'V3','["NONE"]')['false_none'],1)
        self.assertEqual(grade(r,'V4','["P9"]')['invalid_code'],1)
        self.assertEqual(grade(dict(r,positive=False,target='P3'),'V4','["NONE"]')['correct_none'],1)

    def test_prompt_control(self):
        args = ('Task\nP1 name','article',False,False)
        self.assertEqual(messages(*args,'V3'),messages(*args,'V4'))
        self.assertEqual([m['content'] for m in messages(*args,'V0')],list(args[:2]))

    def test_resume(self):
        r = dict(key='x',seed=1,old_hash='',dataset='amazon',size=1,codes=['P1'],
                 strategy='path_all',positive=True,target='P1')
        def mock(row,v):
            return dict(raw='["P1"]' if v in ('V3','V4') else 'P1',seconds=1,
                        input_tokens=1,output_tokens=1,limit=0)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)/'demo'
            run(out,[r],mock)
            run(out,[r],lambda *_:self.fail('Unexpected rerun'))
            self.assertTrue((Path(tmp)/'demo.zip').exists())
