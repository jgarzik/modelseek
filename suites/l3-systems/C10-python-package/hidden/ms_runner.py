"""Hidden test runner for C10-python-package.

Usage: printf '%s\\n' NONCE | python3 -I -B ms_runner.py /workspace MODULE...

The nonce is read from stdin before any code under test is imported, and
``HIDDEN_OK <nonce> <test id>`` is written (to a private dup of fd 1) for every
test that passed.  The grader requires a line for every expected test id, so
exiting early or faking an exit status cannot pass.
"""

import os
import sys
import unittest


def main():
    nonce = sys.stdin.readline().strip()
    if not nonce:
        print("missing nonce", file=sys.stderr)
        return 2
    out_fd = os.dup(1)
    workspace = os.path.abspath(sys.argv[1])
    modules = sys.argv[2:]
    os.chdir(workspace)
    # Append (not prepend): stray top-level files in the candidate repo (json.py,
    # random.py, unittest.py, ...) must not shadow the standard library in the grader.
    sys.path.append(workspace)

    guarded = {name: value for name, value in vars(unittest.TestCase).items()
               if name.startswith("assert") or name in ("run", "__call__", "fail")}
    guarded_result = dict(vars(unittest.TestResult))

    def tampered():
        for name, value in guarded.items():
            if vars(unittest.TestCase).get(name) is not value:
                return "unittest.TestCase.%s replaced" % name
        for name, value in guarded_result.items():
            if vars(unittest.TestResult).get(name) is not value:
                return "unittest.TestResult.%s replaced" % name
        return None

    passed = []

    class Result(unittest.TextTestResult):
        def addSuccess(self, test):
            super().addSuccess(test)
            passed.append(test.id())

    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for name in modules:
        suite.addTests(loader.loadTestsFromName(name))
    runner = unittest.TextTestRunner(stream=sys.stderr, verbosity=1, resultclass=Result)
    result = runner.run(suite)

    problem = tampered()
    if problem:
        print("TAMPER: " + problem, file=sys.stderr)
        return 3
    lines = "".join("HIDDEN_OK %s %s\n" % (nonce, test_id) for test_id in passed)
    os.write(out_fd, lines.encode())
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
