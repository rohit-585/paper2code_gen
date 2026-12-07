"""
Evaluation utilities including BLEU score computation (Paper Section 3.6).
"""

import sacrebleu

class Evaluator:
    def __init__(self):
        pass

    def compute_bleu(self, hypotheses, references):
        """
        Compute cased BLEU score using sacrebleu matching multi-bleu.pl setup.
        hypotheses: list of strings
        references: list of strings (or list of list of strings for multiple references)
        """
        # Ensure references are formatted as a list of lists if single reference
        if isinstance(references[0], str):
            references = [references]

        bleu = sacrebleu.corpus_bleu(hypotheses, references, tokenize="13a")
        return bleu.score
