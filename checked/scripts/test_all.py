"""Contract suite with test-count and skip checks."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
suite=unittest.defaultTestLoader.loadTestsFromNames(
    ['test_basics','test_specialized','test_prefix_signals','test_repairs'])
result=unittest.TextTestRunner(verbosity=2).run(suite)
if result.testsRun!=37 or result.skipped or not result.wasSuccessful():
    raise SystemExit(1)
