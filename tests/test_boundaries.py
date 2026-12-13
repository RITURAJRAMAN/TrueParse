import subprocess
import sys


def test_imports_have_no_native_server_or_worker_side_effects():
    script = """
import sys, threading
before = len(threading.enumerate())
import trueparse
assert 'pdfplumber' not in sys.modules
assert 'fastapi' not in sys.modules
assert len(threading.enumerate()) == before
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=15)


def test_client_import_does_not_import_engine():
    script = """
import sys
import trueparse_client
assert 'trueparse' not in sys.modules
assert 'pdfplumber' not in sys.modules
assert 'fastapi' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=15)
