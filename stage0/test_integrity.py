"""Offline contracts for stage0.integrity: pure stdlib, no I/O fixtures."""
import unittest

import integrity


class TokenStripping(unittest.TestCase):
    def test_prefix_and_pad_suffix(self):
        raw = ('<|startofcontext|><|startoftranscript|><|pnc|>'
               '<|verbatim|><|en|> Hello there.<|endoftext|><pad><pad>')
        clean, junk_found, junk = integrity.strip_special_tokens(raw)
        self.assertEqual(clean, 'Hello there.')
        self.assertTrue(junk_found)
        self.assertIn('<pad>', junk)
        self.assertIn('<|en|>', junk)

    def test_plain_text_untouched(self):
        clean, junk_found, junk = integrity.strip_special_tokens(
            'Just a normal sentence.')
        self.assertEqual(clean, 'Just a normal sentence.')
        self.assertFalse(junk_found)
        self.assertEqual(junk, [])

    def test_pure_junk_strips_to_empty(self):
        clean, junk_found, _ = integrity.strip_special_tokens(
            '<|endoftext|><pad><pad><unk><s></s>')
        self.assertEqual(clean, '')
        self.assertTrue(junk_found)


class MeaningFlip(unittest.TestCase):
    def test_item_517_style_flip_is_high(self):
        result = integrity.meaning_flip(
            "I don't know if you want to take it seriously.",
            "Um, this now I don't know if you won't take it seriously,",
            "am this i don't know if you won't take it seriously yi")
        self.assertEqual(result['risk'], 'high')
        self.assertLess(result['score'], 0.5)

    def test_benign_wording_difference_is_low(self):
        result = integrity.meaning_flip(
            'I have one ready for you and one that is coming later today.',
            "I have one ready for you and one that's coming later today.",
            '')
        self.assertEqual(result['risk'], 'low')
        self.assertGreaterEqual(result['score'], 0.8)

    def test_number_mismatch_is_flagged(self):
        result = integrity.meaning_flip(
            'The meeting is at three in the afternoon.',
            'The meeting is at five in the afternoon.', '')
        self.assertIn(result['risk'], ('medium', 'high'))
        self.assertTrue(any('number mismatch' in r
                            for r in result['reasons']))

    def test_digit_number_mismatch(self):
        result = integrity.meaning_flip(
            'He paid 200 dollars for it.', 'He paid 20 dollars for it.', '')
        self.assertTrue(any('number mismatch' in r
                            for r in result['reasons']))


class Ghost(unittest.TestCase):
    def test_pure_junk_insert_is_suspect(self):
        item = {'n': 1, 'kind': 'insert', 'start': 0.0, 'end': 1.0,
                'escalated': False, 'champion_text': '',
                'cohere_text': ('<|startofcontext|><|en|>'
                                '<|endoftext|><pad><pad>'),
                'third_engine_text': '', 'final_text': ''}
        result = integrity.ghost_assessment(item)
        self.assertTrue(result['suspect'])
        self.assertIn('token_pollution_only', result['reasons'])
        self.assertEqual(result['corroboration'], 0)

    def test_corroborated_insert_is_not_suspect(self):
        item = {'n': 99, 'kind': 'insert', 'start': 0.0, 'end': 1.0,
                'escalated': False,
                'champion': '',
                'cohere': 'just going to build a hut right there and just',
                'third': ('some people are just going to build a hut '
                          'right there just play'),
                'final': ''}
        result = integrity.ghost_assessment(item)
        self.assertFalse(result['suspect'])
        self.assertEqual(result['corroboration'], 2)

    def test_single_engine_escalated_insert_is_suspect(self):
        item = {'n': 98, 'kind': 'insert', 'start': 0.0, 'end': 1.0,
                'escalated': True, 'champion': '',
                'cohere': 'a fairly long piece of uncorroborated speech here',
                'third': '', 'final': ''}
        self.assertTrue(integrity.ghost_assessment(item)['suspect'])


class Normalize(unittest.TestCase):
    def test_schema_b(self):
        item = {'n': 517, 'kind': 'disagreement', 'start': 1.5,
                'end': 2.5, 'escalated': True,
                'champion_text': 'champ', 'cohere_text': 'coh',
                'third_engine_text': 'third', 'final_text': 'fin'}
        canon = integrity.normalize_item(item)
        self.assertEqual(canon, {'n': 517, 'kind': 'disagreement',
                                 'start': 1.5, 'end': 2.5,
                                 'champion': 'champ', 'cohere': 'coh',
                                 'third': 'third', 'final': 'fin'})

    def test_schema_a(self):
        item = {'n': 3, 'kind': 'insert', 'start': 0.0, 'end': 4.0,
                'escalated': False, 'tags': 'OOM', 'champion': '',
                'cohere': 'words', 'third': '', 'final': '',
                'ctx_b': [], 'ctx_a': []}
        canon = integrity.normalize_item(item)
        self.assertEqual(canon['cohere'], 'words')
        self.assertEqual(canon['n'], 3)

    def test_annotate_is_additive(self):
        item = {'n': 517, 'kind': 'disagreement', 'start': 0.0,
                'end': 1.0, 'escalated': True, 'tags': 'OOM,NEG',
                'champion': "I don't know if you want to take it.",
                'cohere': "I don't know if you won't take it.",
                'third': '', 'final': '', 'ctx_b': [], 'ctx_a': []}
        annotated, summary = integrity.annotate_packet([item])
        self.assertNotIn('integrity', item)
        self.assertEqual(annotated[0]['champion'], item['champion'])
        self.assertEqual(annotated[0]['integrity']['meaning']['risk'],
                         'high')
        self.assertTrue(annotated[0]['integrity']['escalate'])
        self.assertEqual(summary['total'], 1)
        self.assertEqual(summary['meaning_high'], 1)


if __name__ == '__main__':
    unittest.main()
