# GPU wake between generation rounds

During generation each GPU computes a small batch, then waits for the rest of the round. A Radeon AI PRO R9700 lowers its clocks in that gap. The next batch then runs at low clocks and takes almost twice as long.

`MOENET_GPU_WAKE=1` on the Linux worker is an experimental option that puts a short load on each card just before its next batch. It is off by default. The Windows site needs no change, and the network protocol stays the same.

~~~sh
MOENET_GPU_WAKE=1 ./moenet --worker --profile mxfp4 --allow-inference --cache-only --resident
~~~

## The effect of a gap

One R9700, 12 routed MXFP4 layers, positions from 16,384 up, 72 batches per value. Median compute time in milliseconds:

| Gap before the batch | 4 rows | 8 rows |
|---:|---:|---:|
| none | 9.9 | 13.3 |
| 10 ms | 13.8 | 18.9 |
| 40 ms | 17.6 | 21.5 |
| 100 ms | 19.0 | 23.3 |

Keeping the card busy during a 100 ms gap brought a 4-row batch back to 9.9 ms. A tiny dispatch every millisecond kept the worker process equally active, but barely helped. The time depends on the state of the GPU, not of the CPU process.

## How it works

- **Second card.** It gets its load when a frame header arrives, while the first card still has to compute.
- **First card.** Nothing announces its next frame. The supervisor remembers the last eight waits between a sent reply and the next header. It starts the load 20 ms before the lower quartile of those waits. If fewer than two of the last eight predictions would have hit, it pauses the timer until they improve.
- **Limits.** The load runs for at most 60 ms per card and round, and stops as soon as the next frame reaches the worker. The native worker also refuses any single request above 60 ms. There is no load during the prompt. After the last round there can be one more load of at most 45 ms.
- **Separation.** The load squares zeros in its own 64 MiB buffer, with its own backend instance. It does not use the model, the KV cache or the scheduler.

## Measured result

Two R9700s with 12 layers each, the Linux site code and a scripted coordinator over a simulated 42 ms link. Rounds with and without wake alternated in blocks, 108 rounds per cell. The coordinator's own waits are the same in both rows of a pair, so the third column leaves them out.

| Coordinator wait | Wake | Round without that wait, median | First card, median | Second card, median | Timer hits | Mean power, first / second card |
|---|---|---:|---:|---:|---:|---:|
| steady, 32-40 ms (rounds of ~130 ms) | off | 94.2 ms | 20.4 ms | 18.7 ms | | 35 / 35 W |
| | on | 81.1 ms | 11.6 ms | 12.6 ms | 107 of 108 | 49 / 57 W |
| steady, 176-184 ms (~275 ms) | off | 94.1 ms | 19.5 ms | 18.9 ms | | 25 / 24 W |
| | on | 81.8 ms | 11.9 ms | 13.0 ms | 107 of 108 | 30 / 33 W |
| switching every 12 rounds | off | 95.4 ms | 21.0 ms | 19.0 ms | | 26 / 26 W |
| | on | 82.5 ms | 13.5 ms | 12.5 ms | 72 of 108 | 34 / 45 W |
| random, 35-180 ms | off | 94.6 ms | 20.2 ms | 18.9 ms | | 28 / 28 W |
| | on | 85.6 ms | 15.7 ms | 12.6 ms | 26 of 108 | 37 / 45 W |

Reply digests were identical with wake on, with wake off, and with an unmodified alpha.8 worker.

## Limits

- Measured on R9700 cards only, with a scripted coordinator. A live session with a Windows coordinator was not tested.
- Irregular rounds gain less, because the first card's timer misses more often.
- Average card power rises during generation. The driver's power sensor averages over time, so treat the values as approximate.

## Timing log

`MOENET_GPU_FRAMES=1` prints one line per frame on the Linux site:

~~~text
MOENET_GPU_FRAME sequence position rows header frame start1 end1 [start2 end2] sent
~~~

The times are in milliseconds on one local clock: header received, whole frame received, start and end of each worker's compute, and reply handed to the socket. `MOENET_GPU_WAKE_ROUNDS` summarizes the first card's timer when a session ends. `early` means the frame came before the load started, `late` means the load had already ended, and `idle` means the timer was not used.
