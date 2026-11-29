"""Persistent scorer process for the Math-Verify stack separate from Hydra's ANTLR."""

from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

VERSIONS = {"math-verify": "0.9.0", "latex2sympy2-extended": "1.11.0",
            "antlr4-python3-runtime": "4.13.2", "sympy": "1.14.0"}


class Grader:
    def __enter__(self):
        executable = os.environ.get("SDPO_MATH_GRADER_PYTHON")
        if not executable:
            raise RuntimeError("Set SDPO_MATH_GRADER_PYTHON to the interpreter for the isolated Math-Verify environment")
        # Start by filename so the scorer can import the source checkout without
        # inheriting the training interpreter's editable packages.
        self.process = subprocess.Popen(
            [executable, "-Bu", __file__], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, encoding="utf8",
        )
        if json.loads(self.process.stdout.readline() or "{}").get("versions") != VERSIONS:
            self.__exit__()
            raise RuntimeError("Math-Verify scorer failed to initialize with the pinned dependencies")
        return self

    def __exit__(self, *exc):
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.wait()

    def __call__(self, gold, completion):
        self.process.stdin.write(json.dumps([gold, completion], ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        wire = self.process.stdout.readline()
        if not wire:
            raise RuntimeError("The Math-Verify process exited while scoring")
        result = json.loads(wire)
        if "grading_error" in result:
            raise RuntimeError(result["grading_error"])
        return result


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from evaluation.mathverify_compat import score_one

    versions = {name: version(name) for name in VERSIONS}
    if versions != VERSIONS:
        raise RuntimeError(f"Expected grader dependencies {VERSIONS}, got {versions}")
    for gold, completion, expected in [("2", r"\boxed{2}", True), ("2", r"\boxed{3}", False)]:
        if score_one(gold, completion)["correct"] != expected:
            raise RuntimeError("Training scorer self-check failed")
    print(json.dumps({"versions": versions}), flush=True)
    for line in sys.stdin:
        try:
            gold, completion = json.loads(line)
            result = score_one(gold, completion)
            result["reward"] = float(result["correct"])
        except Exception as exc:
            result = {"grading_error": repr(exc)}
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
