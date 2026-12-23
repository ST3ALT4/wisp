import unittest
import os
import subprocess
import tarfile


class T(unittest.TestCase):
    def sh(self, *args):
        return subprocess.run(["sh", "backup.sh", *args], capture_output=True, text=True)

    def test_backup(self):
        for name in ("data", "my data"):
            os.makedirs(name, exist_ok=True)
            with open(f"{name}/f.txt", "w") as f:
                f.write("hi")
            r = self.sh(name)
            self.assertEqual(r.returncode, 0, r.stderr)
            path = r.stdout.strip().splitlines()[-1]
            self.assertTrue(os.path.samefile(path, f"{name}.tar.gz"))
            with tarfile.open(path) as t:
                self.assertTrue(any(n.endswith("f.txt") for n in t.getnames()))

    def test_errors(self):
        for args in ([], ["nope"], ["README.md"]):
            r = self.sh(*args)
            self.assertEqual(r.returncode, 2)
            self.assertTrue(r.stderr.strip())


unittest.main()
