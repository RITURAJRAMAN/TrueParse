# TrueParse client

Lightweight Python and CLI client for a TrueParse local API server. It does not
install parsing engines or download model weights. Start the server separately
with the engine's `trueparse serve` command, then submit a PDF:

```sh
trueparse-client report.pdf --base-url http://127.0.0.1:8000 --output result.json
```

No credentials are required. The default mode is native. A partial job writes
the result and exits with code 2; inspect the page issues before using it.

The CLI prints the job ID before polling. Set `--wait-timeout SECONDS` to change its default one-hour wait; a client timeout does not cancel the job.

Use `--mode auto` when automatic routing is enabled on the server. In Python,
`TrueParseClient.download(job_id, destination, format="xlsx")` downloads a
workbook from a server with the `xlsx` extra installed. The client itself
requires no spreadsheet dependencies.
