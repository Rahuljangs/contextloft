"""Explicit Metal integration checks; excluded from the ordinary CPU suite.

Run with CONTEXTLOFT_MLX_TESTS=1 and an optional CONTEXTLOFT_MODEL path.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("CONTEXTLOFT_MLX_TESTS") == "1", "explicit Metal integration test")
class MLXBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx
        from contextloft.mlx_backend import MLXBackend
        cls.mx = mx
        model_path = os.environ.get("CONTEXTLOFT_MODEL")
        if not model_path:
            raise RuntimeError("Set CONTEXTLOFT_MODEL to an already downloaded local model directory")
        cls.backend = MLXBackend(model_path,
                                 dtype=os.environ.get("CONTEXTLOFT_DTYPE", "native"), chunk_size=32)
        cls.prefix = cls.backend.encode("A river flows past a library. The shelves contain books about science. " * 6)[:64]
        assert len(cls.prefix) == 64
        cls.suffix = cls.backend.encode("\nQuestion: What does the library contain?\nAnswer:")

    def state(self):
        state = self.backend.new_state()
        for start in range(0, len(self.prefix), self.backend.chunk_size):
            self.backend.prefill(state, self.prefix[start:start + self.backend.chunk_size])
        return state

    def equal_state(self, left, right):
        self.assertEqual(self.backend.offset(left), self.backend.offset(right))
        for a, b in zip(left, right):
            self.assertEqual(a.keys.shape, b.keys.shape)
            self.assertEqual(a.values.shape, b.values.shape)
            self.assertEqual(a.keys.dtype, b.keys.dtype)
            self.assertEqual(a.values.dtype, b.values.dtype)
            self.assertTrue(self.mx.array_equal(a.keys[..., :a.offset, :], b.keys[..., :b.offset, :]).item())
            self.assertTrue(self.mx.array_equal(a.values[..., :a.offset, :], b.values[..., :b.offset, :]).item())

    def test_identity_return_is_isolated(self):
        identity = self.backend.identity
        identity["prefill_chunk_size"] = 123
        identity["cache_layout"][0]["key_width"] = 999
        self.assertEqual(self.backend.identity["prefill_chunk_size"], 32)
        self.assertNotEqual(self.backend.identity["cache_layout"][0]["key_width"], 999)

    def test_numerical_configuration_cannot_be_reassigned(self):
        before = self.backend.identity
        for name, replacement in (("chunk_size", 123), ("dtype", "float32"),
                                  ("max_context_tokens", 123), ("max_context", 123),
                                  ("eos_token_ids", frozenset({999}))):
            with self.subTest(name=name), self.assertRaises(AttributeError):
                setattr(self.backend, name, replacement)
        self.assertEqual(self.backend.identity, before)

    def test_lossless_roundtrip_and_native_continuation(self):
        prefix = self.state()
        original = self.backend.clone_state(prefix)
        metadata = {"tokens": self.prefix, "purpose": "test"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.safetensors"
            self.backend.save_state(prefix, path, metadata)
            self.equal_state(prefix, original)
            loaded = self.backend.load_state(path, metadata)
            self.equal_state(prefix, loaded)
            raw, _ = self.mx.load(str(path), return_metadata=True)
            self.assertTrue(all(value.shape[2] == len(self.prefix) for value in raw.values()))
            expected = self.backend.generate(prefix, self.suffix, 8, capture_logprobs=True)
            actual = self.backend.generate(loaded, self.suffix, 8, capture_logprobs=True)
            native = self.backend.generate(self.backend.new_state(), self.prefix + self.suffix,
                                           8, capture_logprobs=True)
            self.assertEqual(expected.token_ids, actual.token_ids)
            self.assertEqual(expected.token_ids, native.token_ids)
            self.assertEqual(expected.stopped_on_eos, actual.stopped_on_eos)
            for a, b, c in zip(expected.logprobs, actual.logprobs, native.logprobs):
                self.assertTrue(self.mx.array_equal(a, b).item())
                self.assertTrue(self.mx.array_equal(a, c).item())
            self.equal_state(prefix, loaded)
            self.assertEqual(self.backend.offset(original), len(self.prefix))

    def test_clone_can_change_without_mutating_original(self):
        original = self.state()
        reference = self.backend.clone_state(original)
        fork = self.backend.clone_state(original)
        self.backend.generate(fork, self.suffix, 3)
        self.equal_state(original, reference)
        self.assertGreater(self.backend.offset(fork), self.backend.offset(original))

    def test_metadata_geometry_dtype_and_capacity_rejections(self):
        state = self.state()
        metadata = {"tokens": self.prefix}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.safetensors"
            self.backend.save_state(state, path, metadata)
            with self.assertRaisesRegex(ValueError, "metadata"):
                self.backend.load_state(path, {"tokens": self.prefix + [1]})
            arrays, stored = self.mx.load(str(path), return_metadata=True)
            for variant in ("geometry", "dtype", "capacity", "offset", "identity"):
                edited = dict(arrays)
                envelope = json.loads(stored["storage_bridge"])
                if variant == "geometry":
                    edited["layer.0.keys"] = arrays["layer.0.keys"][:, :, :, :1]
                elif variant == "dtype":
                    edited["layer.0.keys"] = arrays["layer.0.keys"].astype(self.mx.int32)
                elif variant == "capacity":
                    envelope["capacities"][0] = len(self.prefix) - 1
                elif variant == "offset":
                    envelope["offset"] += 1
                else:
                    envelope["identity"]["prefill_chunk_size"] += 1
                invalid = Path(directory) / f"invalid-{variant}.safetensors"
                self.mx.save_safetensors(str(invalid), edited, {"storage_bridge": json.dumps(envelope)})
                with self.subTest(variant=variant), self.assertRaises(ValueError):
                    self.backend.load_state(invalid, metadata)

    def test_input_and_state_rejections(self):
        state = self.backend.new_state()
        with self.assertRaises(ValueError):
            self.backend.generate(state, [], 1)
        with self.assertRaises(ValueError):
            self.backend.generate(state, [1], 0)
        with self.assertRaises(ValueError):
            self.backend.generate(state, [1], self.backend.max_context_tokens)
        with self.assertRaises(ValueError):
            self.backend.prefill(state, [1] * (self.backend.chunk_size + 1))
        with self.assertRaises(ValueError):
            self.backend.prefill(state, [True])
        state[0].offset = 1
        with self.assertRaises(ValueError):
            self.backend.offset(state)

    def test_eos_is_processed_before_return(self):
        prompt = self.suffix
        first = self.backend.generate(self.backend.new_state(), prompt, 1).token_ids[0]
        state = self.backend.new_state()
        # Test the EOS contract independently of a particular chat template.
        with patch.object(self.backend, "_eos_token_ids", frozenset({first})):
            result = self.backend.generate(state, prompt, 8)
        self.assertTrue(result.stopped_on_eos)
        self.assertEqual(result.token_ids, [first])
        self.assertEqual(self.backend.offset(state), len(prompt) + len(result.token_ids))


if __name__ == "__main__":
    unittest.main()
