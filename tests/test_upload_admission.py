import asyncio

from trueparse.server import BodyLimit


def test_upload_concurrency_limit_and_slot_release():
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        sent = []

        async def app(scope, receive, send):
            entered.set()
            await release.wait()

        async def receive():
            return {"type": "http.request", "body": b"ok", "more_body": False}

        async def send(message):
            sent.append(message)

        middleware = BodyLimit(app, max_uploads=1)
        scope = {"type": "http", "method": "POST", "path": "/v1/jobs", "headers": []}
        first = asyncio.create_task(middleware(scope, receive, send))
        await entered.wait()
        try:
            await middleware(scope, receive, send)
            assert sent[0]["status"] == 429
        finally:
            release.set()
            await first
        assert middleware.active_uploads == 0

    asyncio.run(run())


def test_cancellation_is_not_blocked_by_upload_capacity():
    async def run():
        called = []

        async def app(scope, receive, send):
            called.append(True)

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            raise AssertionError("Control request was rejected by upload gate")

        middleware = BodyLimit(app)
        middleware.active_uploads = 4
        await middleware(
            {
                "type": "http",
                "method": "POST",
                "path": "/api/v1/jobs/one/cancel",
                "root_path": "/api",
            },
            receive,
            send,
        )
        assert called == [True]
        assert middleware.active_uploads == 4

    asyncio.run(run())


def test_spool_io_runs_off_event_loop(monkeypatch):
    import io
    import threading

    threads = []

    class Spool(io.BytesIO):
        def write(self, data):
            threads.append(threading.get_ident())
            return super().write(data)

        def read(self, size):
            threads.append(threading.get_ident())
            return super().read(size)

    monkeypatch.setattr("trueparse.server.tempfile.SpooledTemporaryFile", lambda **kwargs: Spool())

    async def run():
        main_thread = threading.get_ident()

        async def app(scope, receive, send):
            assert (await receive())["body"] == b"payload"

        async def receive():
            return {"type": "http.request", "body": b"payload", "more_body": False}

        async def send(message):
            pass

        await BodyLimit(app)({"type": "http", "method": "POST", "path": "/v1/jobs"}, receive, send)
        assert threads and all(thread != main_thread for thread in threads)

    asyncio.run(run())
