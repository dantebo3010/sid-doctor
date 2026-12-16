"""Tests for examples/python_api.py and PYTHON_API.md documented exports."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

import sid_doctor

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PATH = REPO_ROOT / "examples" / "python_api.py"
API_DOC_PATH = REPO_ROOT / "PYTHON_API.md"


class TestPythonApiExample(unittest.TestCase):
    def _run_example(self) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        src_path = str(REPO_ROOT / "src")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
        return subprocess.run(
            [sys.executable, str(EXAMPLE_PATH)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_example_runs_and_prints_expected_sections(self) -> None:
        proc = self._run_example()
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}")
        out = proc.stdout

        expected_snippets = [
            "=== sid-doctor Python API Example (synthetic data) ===",
            "[1] Synthetic embeddings: items=60, dim=12, source=synthetic",
            "[2] Diagnostics (L=3, K=6, seed=42):",
            "health_score=75.4/100 (grade=B)",
            "pre_suffix_collisions=14/60 (23.33%), max_bucket=3",
            "trie=0.00%",
            "[3] Audit (exact, codebook_size_source=user):",
            "unique_base_codes=46/60, collision_rate=23.33%",
            "[4] Compare (seed=42 vs seed=7, common_items=60):",
            "prefix1_ari=0.7663, full_code_ari=0.0707",
            "[5] Codebook Plan (uniform-random baseline, N=60, L=3, target<=5%):",
            "recommended K=9: expected_collision_rate=3.94% (capacity=729)",
            "[6] Repair (deterministic suffix, levels 3->4):",
            "post_repair_uniqueness=1.0000 (60 unique length-4 codes)",
            "[7] Evaluate (CCE on 3 synthetic queries, colliding_targets=1/3):",
            "K=1: sid_hit=0.3333, item_hit=0.1111",
            "[8] Quality Gates (PASS: 2/2 passed):",
        ]
        for snippet in expected_snippets:
            self.assertIn(snippet, out)

    def test_example_is_deterministic(self) -> None:
        run1 = self._run_example()
        run2 = self._run_example()
        self.assertEqual(run1.returncode, 0, msg=run1.stderr)
        self.assertEqual(run2.returncode, 0, msg=run2.stderr)
        self.assertEqual(run1.stdout, run2.stdout)

    def test_documented_exports_exist_in_all(self) -> None:
        text = API_DOC_PATH.read_text(encoding="utf-8")
        all_exports = set(sid_doctor.__all__)
        documented: set[str] = set()

        # 1. Names imported via `from sid_doctor import ...` in code blocks
        for match in re.finditer(r"from\s+sid_doctor\s+import\s+([^\n]+)", text):
            names_part = match.group(1).strip()
            if names_part.startswith("("):
                continue
            for raw in names_part.split(","):
                name = raw.strip()
                if name:
                    documented.add(name)

        # 2. Leading backticked symbol names on bullet items under "Key Exports & Signatures"
        in_exports_section = False
        for line in text.splitlines():
            if line.startswith("### Key Exports & Signatures"):
                in_exports_section = True
                continue
            if line.startswith("#"):
                in_exports_section = False
                continue
            if in_exports_section and line.startswith("- `"):
                for sym in re.findall(
                    r"`([A-Za-z_][A-Za-z0-9_]*)(?:\([^`]*\))?(?:\s*->\s*[^`]*)?`",
                    line,
                ):
                    documented.add(sym)

        self.assertGreater(len(documented), 20, "Expected to parse documented exports from PYTHON_API.md")
        missing = sorted(documented - all_exports)
        self.assertEqual(
            missing,
            [],
            msg=f"Symbols documented as sid_doctor exports but missing from sid_doctor.__all__: {missing}",
        )
        for name in sorted(documented):
            self.assertTrue(hasattr(sid_doctor, name), msg=f"sid_doctor.{name} does not exist")


if __name__ == "__main__":
    unittest.main()
