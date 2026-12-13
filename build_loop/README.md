# Local build loop

The default checkout has **no reporting service configured**. It runs locally.
The console commands work in both `./ucc` and `python3 -S ucc.pyz`.
The optimization scripts need the full checkout.

    python3 -S experimental/ptx/benchmark.py --tune-build run/first --rounds 3 --min-gain 5

Use a new directory each time. [BuildOptions](tuning.py) stores the output
folder, rounds, large-workload switch, OpenCL and Vulkan subgroup switches,
local Markdown preview and minimum improvement. The default threshold is
zero. With 5, a candidate must reduce median host time by at least 5% to
replace the verified optimized default. Read manifest.json for measured
times and artifact hashes. The [PTX guide](../experimental/ptx/README.md)
describes the two available fixtures. Reporting permission is independent
of build options.

## Optimization reporting

- `reporting status` shows the destination, consent state, pending count
  and latest local events by kind.
- `reporting enable` shows the terms before acceptance on configured builds.
  With no receiver the command leaves reporting disabled.
- `reporting disable` clears the saved acceptance, notices and pending
  optimization reports. In-flight and delivered reports cannot be recalled.
  The next configured optimization requires a fresh decision.

With a receiver configured, the first optimization of each version on this OS account asks
for ENABLE or cancellation before running. No response cancels. A changed
notice or endpoint also requires fresh acceptance. Before asking, the client discards the previous queue and delivery history. Ordinary translation, sweep
benchmarks and validation remain independent. The separate community test
has its own reset consent command.

Each completed PTX tuning build or source tuning case queues a summary
for background delivery. An interrupted build may have no summary.
Fields include a random per-report ID for duplicate detection, version,
device/driver label, backend, category, size, width, strategy, attempt and
rejection counts and timing. A null timing indicates no passing source
candidate. No raw report files, code, prompts, paths or error strings are
sent. Google processes requests including network addresses. A configured
receiver stores results in the project owner's Drive. Never publish the
private folder ID or an account credential in this repository.

The worker attempts delivery immediately, then after 2 and 10 seconds.
Later runs can retry pending items. Each worker retains at most 50 pending
reports and tries up to eight. Local state lives in
`~/.config/unlockCUDA/optimization`. A delay of at least three seconds,
a retry, deferred delivery or worker launch problem sets one notice for the
next interactive ucc prompt, signed `cu-bot>`. The last 64 attempts retain
UTC time, attempt number, duration and outcome locally. A later authorized
report carries a rolling snapshot of success, timeout, HTTP 5xx, network,
unconfirmed, retry and slow counts plus average milliseconds. Snapshots
can overlap, so do not sum them as independent events. A slow connection
alone cannot identify a server issue. Disabling clears this history. Check status for details. No extra network
messages are sent for these events. The browser guide explains the commands
but cannot inspect local state.

## Maintainer setup

Use [Drive.gs](Drive.gs) in a standalone Google Apps Script project. Set
REPORT_FOLDER_ID in Script Properties to a private folder ID. Review the
permissions before deploying. A web app executing as its owner can write
with that owner's Drive permissions. Prefer a dedicated account. Allowing
anonymous submissions also allows spam and fabricated timings. The receiver
validates fields, serializes writes, deduplicates report IDs and limits
new files to 500 per UTC day. These measures do not prevent quota exhaustion.
Treat community measurements as untrusted. Decide retention and publish
the final notice before enabling distribution.

Use the deployed HTTPS /exec URL in reporting.py only after review. Rebuild
with `python3 -S package.py` and update the preview notices in README.md and
help/index.html before distribution. Test with a disposable report and
confirm receipt. No endpoint is loaded from user projects.
