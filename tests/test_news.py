import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from htc.adapters.news import code_path, convert
from htc.datasets import load_dataset


class News(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(code_path('GMIL'), ('GCAT', 'GMIL'))
        self.assertEqual(code_path('C1511'), ('CCAT','C15','C151','C1511'))

    def test_join(self):
        nodes = [dict(id=i, name=str(i), parents=[i-1] if i else []) for i in range(3)]
        with TemporaryDirectory() as tmp:
            src, out = Path(tmp)/'input', Path(tmp)/'output'
            row = dict(id='1', split='test', text='Haber')
            src.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                convert(src,out,'rcv1',nodes,{'1':[[0]],'2':[[0]]})
            convert(src,out,'rcv1',nodes,{'1':[[0,1]]})
            self.assertEqual(load_dataset(out).documents['rcv1:1'].paths, ((0,1),))
            tr = Path(tmp)/'tr'
            for path in ([0,1], [0,2,1]):
                src.write_text(json.dumps(dict(row,paths=[path])))
                with self.assertRaises(ValueError):
                    convert(src,tr,'trt_haber',nodes)
            src.write_text(json.dumps(dict(row,paths=[[0,1,2]])))
            convert(src,tr,'trt_haber',nodes)
            self.assertEqual(load_dataset(tr).documents['trt_haber:1'].features.language,'tr')
