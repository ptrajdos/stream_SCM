import unittest

import stream_scm


class VersionTest(unittest.TestCase):

    def test_version(self):
        self.assertIsInstance(stream_scm.__version__, str)


if __name__ == "__main__":
    unittest.main()
