import unittest

from evals.run_security import run_all_security_evals


class SecurityEvalsTest(unittest.TestCase):
    def test_all_security_cases_pass(self):
        report = run_all_security_evals()
        self.assertTrue(report["all_passed"], report)
        self.assertEqual(report["passed_count"], 3)
