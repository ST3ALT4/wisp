import unittest
import os
from unittest import mock

import config


class T(unittest.TestCase):
    def load(self, **env):
        with mock.patch.dict(os.environ, env):
            return config.load("app.ini")

    def test_plain(self):
        self.assertEqual(self.load(), {"server": {"host": "localhost", "port": "8080"}, "log": {"level": "info"}})

    def test_override(self):
        got = self.load(APP_SERVER_PORT="9", APP_LOG_LEVEL="debug", APP_SERVER_NEW="x", APP_OTHER_KEY="y", PORT="1")
        self.assertEqual(got, {"server": {"host": "localhost", "port": "9"}, "log": {"level": "debug"}})


unittest.main()
