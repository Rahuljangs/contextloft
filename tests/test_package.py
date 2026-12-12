"""Distribution/public API checks and a lock held by an independent process."""
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import contextloft
from contextloft import PrefixStore, StateBridge, StreamingService, TokenEvent
from contextloft.demo import run_demo
from contextloft.testing import DeterministicBackend


class PackageTests(unittest.TestCase):
    def test_public_namespace_and_distribution_version(self):
        self.assertEqual(importlib.metadata.version("contextloft"), contextloft.__version__)
        self.assertIs(contextloft.StateBridge, StateBridge)
        self.assertIs(contextloft.PrefixStore, PrefixStore)
        self.assertIs(contextloft.StreamingService, StreamingService)
        self.assertIs(contextloft.TokenEvent, TokenEvent)
        for name in contextloft.__all__:
            self.assertTrue(hasattr(contextloft, name), name)

    def test_core_import_does_not_import_accelerator_or_array_libraries(self):
        result = subprocess.run([sys.executable, "-I", "-c", (
            "import contextloft, sys; "
            "assert not any(n.split('.')[0] in {'mlx', 'mlx_lm', 'numpy', 'torch'} "
            "for n in sys.modules)"
        )], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cross_process_store_lock_and_release(self):
        script = """
import sys
from contextloft import PrefixStore
try:
    with PrefixStore(sys.argv[1], 10000):
        print('opened')
except BlockingIOError:
    print('locked')
"""
        with tempfile.TemporaryDirectory() as directory:
            def attempt():
                result = subprocess.run([sys.executable, "-I", "-c", script, directory],
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                return result.stdout.strip()
            with PrefixStore(Path(directory), 10000):
                self.assertEqual(attempt(), "locked")
            self.assertEqual(attempt(), "opened")

    def test_offline_demo_restores_from_disk_and_matches_native(self):
        with tempfile.TemporaryDirectory() as directory:
            first = run_demo(directory)
            second = run_demo(directory)
        self.assertEqual(first["first_cache_source"], "none")
        self.assertEqual(second["first_cache_source"], "disk_prefix")
        self.assertEqual(first["reopened_cache_source"], "disk_prefix")
        self.assertEqual(first["reused_tokens"], 8)
        self.assertTrue(first["native_parity"])
        self.assertTrue(first["streaming_parity"])
        self.assertEqual(first["token_ids"], second["token_ids"])

    def test_example_backend_session_restores_operation_history(self):
        backend = DeterministicBackend()
        prompt = list(range(9))
        native_state = backend.new_state()
        expected_first = backend.generate(native_state, prompt, 3, True)
        expected_second = backend.generate(native_state, [77, 78, 79], 3, True)
        with tempfile.TemporaryDirectory() as directory:
            with StateBridge(backend, directory, 100000) as bridge:
                first = bridge.generate(prompt, 3, session_id="example", capture_logprobs=True)
            with StateBridge(DeterministicBackend(), directory, 100000) as bridge:
                second = bridge.generate(prompt + first.token_ids + [77, 78, 79], 3,
                                         session_id="example", capture_logprobs=True)
        self.assertEqual(first.token_ids, expected_first.token_ids)
        self.assertEqual(second.token_ids, expected_second.token_ids)
        self.assertEqual(second.logprobs, expected_second.logprobs)
        self.assertEqual(second.cache_source, "disk_session")

    def test_example_backend_rejects_invalid_saved_layout(self):
        backend = DeterministicBackend()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text(json.dumps({"state": {"tokens": [1], "blocks": [2]},
                                        "metadata": {}}))
            with self.assertRaisesRegex(ValueError, "layout"):
                backend.load_state(path, {})

    def test_module_demo_runs_outside_source_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-I", "-m", "contextloft.demo"],
                                    cwd=directory, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output["reopened_cache_source"], "disk_prefix")


if __name__ == "__main__":
    unittest.main()
