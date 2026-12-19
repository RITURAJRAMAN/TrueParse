"""Account for and terminate the worker's interpreter process tree."""


def process_tree_rss(pid):
    import psutil

    root = psutil.Process(pid)
    total = 0
    for process in [root, *root.children(recursive=True)]:
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def process_tree_cpu(pid):
    import psutil

    root = psutil.Process(pid)
    samples = {}
    for process in [root, *root.children(recursive=True)]:
        try:
            times = process.cpu_times()
            samples[process.pid, process.create_time()] = times.user + times.system
        except psutil.NoSuchProcess:
            pass
    return samples


def kill_process_tree(child):
    import psutil

    try:
        root = psutil.Process(child.pid)
        descendants = root.children(recursive=True)
    except psutil.NoSuchProcess:
        descendants = []
    # A Windows venv launcher is a separate process from the interpreter.
    # Killing just Popen.pid leaves in-flight parsing alive in its child.
    for process in reversed(descendants):
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    if child.poll() is None:
        child.kill()
    child.wait()
    psutil.wait_procs(descendants, timeout=5)
