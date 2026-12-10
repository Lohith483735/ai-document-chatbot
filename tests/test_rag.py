import unittest
from unittest.mock import patch
import numpy as np
from rag import split_text, Chunk, build_index, answer

class TestRag(unittest.TestCase):
    def test_split(self):
        self.assertEqual(split_text('abcdefghij', 6, 2), ['abcdef', 'efghij', 'ij'])
        self.assertEqual(split_text('  '), [])

    def test_empty(self):
        with self.assertRaises(ValueError):
            build_index([])

    @patch('rag.call')
    @patch('rag.embed')
    def test_retrieval(self, embed, call):
        embed.side_effect = [np.array([[1, 0], [0, 1]], dtype='float32'), np.array([[1, 0]], dtype='float32')]
        call.return_value = {'message': {'content': 'Answer [1]'}}
        chunks = [Chunk('a.pdf', 1, 'Relevant'), Chunk('b.pdf', 2, 'Other')]
        text, sources = answer('Question', chunks, build_index(chunks), k=1)
        self.assertEqual(sources, [chunks[0]])
        self.assertEqual(text, 'Answer [1]')
