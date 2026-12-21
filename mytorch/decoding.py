"""
Decoders that turn per-frame CTC probabilities into a symbol string.

``y_probs`` has shape ``(len(symbol_set) + 1, T, 1)`` with the blank at index 0.
Both decoders handle one sequence at a time and expect single-character symbols.
"""

import numpy as np


class GreedySearchDecoder:
    """Take the best symbol per frame, then merge repeats and drop blanks."""

    def __init__(self, symbol_set):
        self.symbol_set = symbol_set

    def decode(self, y_probs):
        """Return the decoded string and the probability of the greedy path."""
        blank = 0
        decoded = []
        path_prob = 1.0
        previous = None

        for t in range(y_probs.shape[1]):
            frame = y_probs[:, t, 0]
            best = np.argmax(frame)
            path_prob *= frame[best]
            if best != blank and best != previous:
                decoded.append(self.symbol_set[best - 1])
            previous = best
        return "".join(decoded), path_prob


class BeamSearchDecoder:
    """
    Prefix beam search.

    Each prefix is scored twice: once for paths that end in a blank and once for
    paths that end in a symbol. The split is needed because repeating the last
    symbol only starts a new one if a blank came in between.
    """

    def __init__(self, symbol_set, beam_width):
        self.symbol_set = symbol_set
        self.beam_width = beam_width

    def decode(self, y_probs):
        """Return the best string and a dict of every surviving string's score."""
        blank_paths = {"": y_probs[0, 0, 0]}
        symbol_paths = {sym: y_probs[i + 1, 0, 0] for i, sym in enumerate(self.symbol_set)}

        for t in range(1, y_probs.shape[1]):
            y = y_probs[:, t, 0]
            blank_paths, symbol_paths = self.prune(blank_paths, symbol_paths)
            blank_paths, symbol_paths = (
                self.extend_with_blank(blank_paths, symbol_paths, y),
                self.extend_with_symbol(blank_paths, symbol_paths, y),
            )

        merged_paths = dict(blank_paths)
        for path, score in symbol_paths.items():
            merged_paths[path] = merged_paths.get(path, 0) + score
        return max(merged_paths, key=merged_paths.get), merged_paths

    def extend_with_blank(self, blank_paths, symbol_paths, y):
        updated = {}
        for paths in (blank_paths, symbol_paths):
            for path, score in paths.items():
                updated[path] = updated.get(path, 0) + score * y[0]
        return updated

    def extend_with_symbol(self, blank_paths, symbol_paths, y):
        updated = {}
        for path, score in blank_paths.items():
            for i, sym in enumerate(self.symbol_set):
                updated[path + sym] = updated.get(path + sym, 0) + score * y[i + 1]

        for path, score in symbol_paths.items():
            for i, sym in enumerate(self.symbol_set):
                new_path = path if sym == path[-1] else path + sym
                updated[new_path] = updated.get(new_path, 0) + score * y[i + 1]
        return updated

    def prune(self, blank_paths, symbol_paths):
        """Keep the ``beam_width`` best scores, plus any ties at the cutoff."""
        scores = sorted([*blank_paths.values(), *symbol_paths.values()], reverse=True)
        cutoff = scores[min(self.beam_width, len(scores)) - 1]
        return (
            {p: s for p, s in blank_paths.items() if s >= cutoff},
            {p: s for p, s in symbol_paths.items() if s >= cutoff},
        )
