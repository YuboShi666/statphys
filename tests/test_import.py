import unittest


class ImportTest(unittest.TestCase):
    def test_import(self):
        import statphys

        self.assertEqual(statphys.__name__, "statphys")
