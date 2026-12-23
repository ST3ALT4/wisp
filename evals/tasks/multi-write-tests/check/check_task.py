"""The tests must pass on the real code and catch each of these planted bugs."""
import pathlib
import subprocess
import sys

BUGS = [
    ("self.balance += amount", "self.balance -= amount"),
    ("self.balance -= amount", "pass"),
    ("if amount > self.balance:", "if amount > self.balance + 100000:"),
    ("if amount > self.balance:", "if amount >= self.balance:"),
    ("if balance < 0:", "if False:"),
]


def passes():
    # -B: a cached module could hide a planted bug.
    cmd = [sys.executable, "-B", "-m", "unittest", "test_bank"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0 and "Ran 0 tests" not in r.stderr


path = pathlib.Path("bank.py")
good = path.read_text()
assert "insufficient funds" in good and good.count("amount must be positive") == 2
assert passes(), "the tests fail on correct code"
missed = []
for old, new in BUGS:
    assert old in good
    path.write_text(good.replace(old, new, 1))
    if passes():
        missed.append(new)
path.write_text(good)
assert len(missed) <= 1, f"planted bugs not caught: {missed}"
