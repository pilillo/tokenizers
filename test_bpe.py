import unittest
from collections import Counter
from bpe import get_stats, merge_vocab

class TestBPE(unittest.TestCase):

    def test_get_stats(self):
        vocab = {'l o w': 1, 'l o w e s t': 1}
        pairs = get_stats(vocab)
        expected_pairs = Counter({('l', 'o'): 2, ('o', 'w'): 2, ('w', 'e'): 1, ('e', 's'): 1, ('s', 't'): 1})
        self.assertEqual(pairs, expected_pairs)

    def test_get_stats_empty_vocab(self):
        vocab = {}
        pairs = get_stats(vocab)
        self.assertEqual(pairs, Counter())

    def test_get_stats_with_frequencies(self):
        vocab = {'n e w': 2, 'w i d e r': 3}
        pairs = get_stats(vocab)
        expected_pairs = Counter({
            ('n', 'e'): 2, ('e', 'w'): 2,
            ('w', 'i'): 3, ('i', 'd'): 3, ('d', 'e'): 3, ('e', 'r'): 3
        })
        self.assertEqual(pairs, expected_pairs)

    def test_merge_vocab(self):
        vocab = {'l o w': 1, 'l o w e s t': 1}
        pair_to_merge = ('l', 'o')
        new_vocab = merge_vocab(pair_to_merge, vocab)
        expected_vocab = {'lo w': 1, 'lo w e s t': 1}
        self.assertEqual(new_vocab, expected_vocab)

    def test_merge_vocab_no_change(self):
        vocab = {'l o w': 1}
        pair_to_merge = ('x', 'y')
        new_vocab = merge_vocab(pair_to_merge, vocab)
        self.assertEqual(new_vocab, vocab)

    def test_merge_vocab_multiple_occurrences(self):
        vocab = {'a b a b': 1}
        pair_to_merge = ('a', 'b')
        new_vocab = merge_vocab(pair_to_merge, vocab)
        # The simple replace in the original code will replace all occurrences
        expected_vocab = {'ab ab': 1}
        self.assertEqual(new_vocab, expected_vocab)

if __name__ == '__main__':
    unittest.main()
