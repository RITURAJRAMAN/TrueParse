import subprocess
import sys

import psutil

from trueparse.processes import kill_process_tree, process_tree_rss


def test_interpreter_memory_and_termination_include_launcher_children():
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time; allocation=bytearray(48*1024*1024); print('ready', flush=True); time.sleep(60)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    descendants = []
    try:
        assert child.stdout.readline().strip() == "ready"
        descendants = psutil.Process(child.pid).children(recursive=True)
        assert process_tree_rss(child.pid) >= 48 * 1024 * 1024
    finally:
        kill_process_tree(child)
        child.stdout.close()
    assert child.poll() is not None
    assert all(not p.is_running() or p.status() == psutil.STATUS_ZOMBIE for p in descendants)
