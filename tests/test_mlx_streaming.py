"""Opt-in Metal checks for the callback path and cooperative cancellation.

Run with CONTEXTLOFT_MLX_TESTS=1; CONTEXTLOFT_MODEL and
CONTEXTLOFT_DTYPE select another already-downloaded model and precision.
"""
import json
import os
from pathlib import Path
import threading
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("CONTEXTLOFT_MLX_TESTS") == "1", "explicit Metal integration test")
class MLXStreamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx
        from contextloft.mlx_backend import MLXBackend
        from contextloft.types import GenerationCancelled
        cls.mx = mx
        cls.cancelled = GenerationCancelled
        model_path = os.environ.get("CONTEXTLOFT_MODEL")
        if not model_path:
            raise RuntimeError("Set CONTEXTLOFT_MODEL to an already downloaded local model directory")
        cls.backend = MLXBackend(model_path,
                                 dtype=os.environ.get("CONTEXTLOFT_DTYPE", "native"), chunk_size=32)
        cls.prompt = cls.backend.encode("The library beside the river contains books about science. " * 10)[:75]
        assert len(cls.prompt) == 75

    def native(self, state, prompt, maximum):
        """Reference the installed native iterator directly, not our wrapper."""
        from mlx_lm.generate import generate_step
        output, probabilities = [], []
        iterator = generate_step(self.mx.array(prompt, dtype=self.mx.int32), self.backend.model,
                                 max_tokens=maximum, prompt_cache=state,
                                 prefill_step_size=self.backend.chunk_size)
        try:
            for token, logprobs in iterator:
                output.append(int(token))
                probabilities.append(logprobs)
                if token in self.backend.eos_token_ids:
                    break
        finally:
            iterator.close()
            self.mx.eval([layer.state for layer in state], probabilities)
            self.backend.synchronize()
        return output, probabilities

    def equal_state(self, left, right):
        self.assertEqual(self.backend.offset(left), self.backend.offset(right))
        for a, b in zip(left, right):
            self.assertEqual(a.keys.shape, b.keys.shape)
            self.assertEqual(a.values.shape, b.values.shape)
            self.assertTrue(self.mx.array_equal(a.keys[..., :a.offset, :], b.keys[..., :b.offset, :]).item())
            self.assertTrue(self.mx.array_equal(a.values[..., :a.offset, :], b.values[..., :b.offset, :]).item())

    def test_callbacks_preserve_native_tokens_probabilities_and_cache(self):
        reference_state = self.backend.new_state()
        expected, probabilities = self.native(reference_state, self.prompt, 8)
        streamed_state = self.backend.new_state()
        seen = []
        result = self.backend.generate(streamed_state, self.prompt, 8, capture_logprobs=True,
                                       on_token=lambda token, probs: seen.append((token, probs)),
                                       cancel=lambda: False)
        self.assertEqual(result.token_ids, expected)
        self.assertEqual([token for token, _ in seen], expected)
        self.assertEqual(len(result.logprobs), len(probabilities))
        for actual, (_, callback_probs), native in zip(result.logprobs, seen, probabilities):
            self.assertIs(actual, callback_probs)
            self.assertTrue(self.mx.array_equal(actual, native).item())
        self.equal_state(reference_state, streamed_state)

    def test_max_one_preserves_lookahead_without_capturing_probabilities(self):
        reference_state = self.backend.new_state()
        expected, _ = self.native(reference_state, self.prompt, 1)
        state = self.backend.new_state()
        seen = []
        result = self.backend.generate(state, self.prompt, 1,
                                       on_token=lambda token, probs: seen.append((token, probs)))
        self.assertEqual(result.token_ids, expected)
        self.assertEqual(seen, [(expected[0], None)])
        self.assertIsNone(result.logprobs)
        self.assertEqual(self.backend.offset(state), len(self.prompt) + 1)
        self.equal_state(reference_state, state)

    def test_eos_callback_occurs_once_after_its_token_is_processed(self):
        # Designate the native first token as a stop token to test this branch
        # reproducibly on every supported local model, without prompt luck.
        reference_state = self.backend.new_state()
        expected, _ = self.native(reference_state, self.prompt, 1)
        state = self.backend.new_state()
        seen = []
        with patch.object(self.backend, "_eos_token_ids", frozenset({expected[0]})):
            result = self.backend.generate(state, self.prompt, 8,
                                           on_token=lambda token, probs: seen.append(token))
        self.assertEqual(seen, expected)
        self.assertEqual(result.token_ids, expected)
        self.assertTrue(result.stopped_on_eos)
        self.equal_state(reference_state, state)

    def test_cancel_before_work_leaves_state_empty(self):
        state = self.backend.new_state()
        seen = []
        with self.assertRaises(self.cancelled):
            self.backend.generate(state, self.prompt, 8, cancel=lambda: True,
                                  on_token=lambda token, probs: seen.append(token))
        self.assertEqual(self.backend.offset(state), 0)
        self.assertEqual(seen, [])

    def test_cancel_during_native_prefill_stops_at_chunk_boundary(self):
        state = self.backend.new_state()
        seen = []
        with self.assertRaises(self.cancelled):
            self.backend.generate(state, self.prompt, 8,
                                  cancel=lambda: self.backend.offset(state) >= self.backend.chunk_size,
                                  on_token=lambda token, probs: seen.append(token))
        self.assertEqual(seen, [])
        self.assertEqual(self.backend.offset(state), self.backend.chunk_size)
        expected = self.backend.new_state()
        self.backend.prefill(expected, self.prompt[:self.backend.chunk_size])
        self.equal_state(expected, state)

    def test_cancel_after_first_callback_closes_at_emitted_token(self):
        state = self.backend.new_state()
        stop = threading.Event()
        seen = []

        def on_token(token, probabilities):
            seen.append(token)
            stop.set()

        with self.assertRaises(self.cancelled):
            self.backend.generate(state, self.prompt, 8, on_token=on_token, cancel=stop.is_set)
        reference = self.backend.new_state()
        expected, _ = self.native(reference, self.prompt, 1)
        self.assertEqual(seen, expected)
        self.equal_state(reference, state)
        # A following independent call must still work after iterator closure.
        fresh = self.backend.generate(self.backend.new_state(), self.prompt, 1)
        self.assertEqual(fresh.token_ids, expected)

    def test_callback_failure_closes_iterator_and_materializes_state(self):
        state = self.backend.new_state()

        def fail(token, probabilities):
            raise LookupError("consumer failed")

        with self.assertRaisesRegex(LookupError, "consumer failed"):
            self.backend.generate(state, self.prompt, 8, on_token=fail)
        reference = self.backend.new_state()
        self.native(reference, self.prompt, 1)
        self.equal_state(reference, state)


if __name__ == "__main__":
    unittest.main()
