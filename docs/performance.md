# Performance

This document compares the synchronous and the [asynchronous](async-persistence.md) SQLite backend, and explains the default settings. In short:

- With the synchronous backend, each write stops the event loop until it is committed. With the asynchronous backend, commits run in another thread.
- The asynchronous backend stores more events per second only if several writes are waiting, because they share a transaction. A single producer that awaits each event is not faster.
- For an in-memory database and for single small queries, the asynchronous backend is slower.

## Measuring it yourself

```bash
python scripts/benchmark_persistence.py
```

The script takes less than a minute and needs a source checkout. `--events` and `--repetitions` change its size. Each cell is the median of three repetitions, with the smallest and the largest value in parentheses. The numbers here are from Windows 11 with 8 CPUs, Python 3.14.7, and SQLite 3.53.1. Commits depend on the disk, so compare rows with each other, not with other machines.

**Lag** is the time for which a callback that is ready has to wait for the event loop. The first row shows it without any writes.

## Writing events

| Database file | Events per second | Lag, median (ms) | Lag, p99 (ms) |
| --- | ---: | ---: | ---: |
| no writes | – | 0.07 (0.06–0.07) | 0.20 (0.17–0.26) |
| synchronous, 1 producer | 182 (181–198) | 2.8 (2.5–2.9) | 6.5 (5.6–9.9) |
| asynchronous, 1 producer | 180 (165–187) | 0.09 (0.08–0.10) | 0.43 (0.28–6.4) |
| synchronous, 50 producers | 194 (194–203) | 249 (238–249) | 260 (247–263) |
| asynchronous, 50 producers | 3720 (3702–3730) | 0.08 (0.08–0.09) | 0.29 (0.28–12.9) |
| asynchronous, submit and flush | 7913 (7737–8377) | 0.09 (0.09–0.09) | 0.77 (0.47–0.82) |

A commit takes about five milliseconds on this machine, whatever it contains. The number of events per commit therefore decides the throughput.

The asynchronous backend does not remove all lag. Its thread shares the interpreter with the event loop, and single delays of 10 to 20 ms occurred with many producers.

| `save_events` | Synchronous, events per second | Asynchronous, events per second |
| --- | ---: | ---: |
| batches of 10 | 1557 (1514–1925) | 1777 (1682–1784) |
| batches of 100 | 10111 (9989–10311) | 10026 (9991–10556) |
| batches of 1000 | 23040 (21774–23311) | 22650 (22553–23223) |

If you already have your events in batches, both backends are equally fast.

| Other writes | Synchronous, per second | Asynchronous, per second |
| --- | ---: | ---: |
| new runs, 1 producer | 203 (200–209) | 191 (188–193) |
| new runs, 50 producers | not measured | 2155 (1733–2211) |
| events in memory, 1 producer | 3860 (3744–4134) | 1982 (1704–2512) |
| events in memory, 50 producers | not measured | 9421 (8690–10766) |

## Concurrent agents

20 agents record 10 events each, and wait 5 ms between them as if for a model.

| | Total (ms) | Lag, median (ms) | Lag, p99 (ms) |
| --- | ---: | ---: | ---: |
| no storage | 64 (64–65) | 0.08 (0.07–0.08) | 0.36 (0.28–0.48) |
| synchronous | 1262 (1246–1269) | 49.8 (46.7–52.3) | 121 (120–129) |
| asynchronous, each event awaited | 184 (183–191) | 0.09 (0.09–0.09) | 0.65 (0.35–0.72) |
| asynchronous, events submitted | 109 (107–110) | 0.09 (0.09–0.11) | 0.94 (0.61–1.5) |

Real model calls take far longer than 5 ms, so storage is a smaller part of a real run. The blocked event loop remains.

## Queries

| Latency (ms) | Synchronous | Asynchronous |
| --- | ---: | ---: |
| `get_run` | 0.24 (0.24–0.24) | 0.40 (0.40–0.41) |
| `get_events`, 1000 events | 13.5 (13.3–13.9) | 13.5 (13.1–13.6) |
| `query_runs`, 50 runs | 1.0 (1.0–1.0) | 1.2 (1.2–1.4) |

Queries and writes of one asynchronous backend run one after the other. A long `get_events` delays the writes behind it, so use `iter_events` for long histories.

## Memory and closing

While the storage thread was stopped and 5000 events were submitted, memory grew by 3.6 MB with a capacity of 1000, where submitting waited, and by 17.5 MB with a capacity of 100,000. The capacity counts records, not bytes, so events with large payloads need more.

| Pending events | `close()` (ms) |
| ---: | ---: |
| 0 | 0.59 (0.55–0.66) |
| 100 | 8.4 (8.4–8.9) |
| 1000 | 95 (95–103) |
| 5000 | 810 (809–832) |

`TraceRecorder` keeps the events of all runs. Call `clear_run` in a program that runs for long.

## Why there is no flush interval

Many systems collect writes for a few milliseconds before they commit. AgentGuard commits at once, and groups what arrives during the previous commit. An experiment added a waiting time before each commit:

| Events per second | No waiting | 2 ms | 5 ms | 10 ms |
| --- | ---: | ---: | ---: | ---: |
| 1 producer | 167 | 123 | 87 | 61 |
| 10 producers | 1033 | 963 | 731 | 536 |
| 50 producers | 2829 | 2549 | 2208 | 1814 |
| submitted without waiting | 5835 | 5914 | 5901 | 5852 |

Waiting made awaited writes slower and gave submitted ones nothing, since the differences in the last row are noise. The groups are already large without it: 47.6 of 50 possible events on average. So there is a bounded queue, but no additional buffer.

## Default settings

These numbers come from the same experiment. They were measured while other programs used the machine.

| `batch_size` | 1 | 10 | 100 | 500 | 1000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Events per second, submitted | 187 | 1117 | 5824 | 15096 | 15330 |

100 is the default. It is far more than agents usually produce, and keeps a transaction short, during which other connections cannot write. Set it to 500 if you import large numbers of events by submitting them.

| `capacity` | 100 | 1000 | 10,000 |
| --- | ---: | ---: | ---: |
| Events per second, submitted | 3031 | 3993 | 4094 |
| Median time until an event is stored (ms) | 31 | 245 | 968 |

1000 is the default. A larger queue is hardly faster. It delays events more, needs more memory, and loses more if the process is killed.
