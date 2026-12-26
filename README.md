# Queuesight

Measures waiting times from an ordinary CCTV camera: how many people are in the queue, how long each has waited, how long service takes, and who gives up. It runs on a laptop CPU and blurs every head it finds before a picture leaves the program.

**Stack:** Python, ONNX Runtime, D-FINE, a ByteTrack tracker written from the paper, OpenCV, FastAPI, SQLite, GitHub Actions

![Live waiting times over people in a queue area](docs/demo.gif)

**Demo video** (50 seconds, with captions; also in [docs](docs/demo.mp4)):

https://github.com/user-attachments/assets/e4fb1ff2-9757-400e-91f0-a31f3d7c9ee3

*Video: MOT17-04 by Milan et al., [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), with zones, timers and blur added. It is a street, used here as a stand-in for a branch.*

## Features

- Draw queues and counters on the picture with the mouse
- A timer over each waiting person, and live averages
- An alert when a queue stays too long, without flickering
- An estimate of the wait for a customer who joins now
- Only events are stored, such as "a wait of 4 minutes ended". No pictures, faces or names

| | |
| --- | --- |
| **Dashboard**<br>![Dashboard](docs/dashboard.png) | **Drawing a zone**<br>![Drawing a zone](docs/editor.png) |

## Run it

You need [uv](https://docs.astral.sh/uv/). The detector is 42 MB.

```sh
uv sync
uv run python -m queuesight.download
export QUEUESIGHT_SOURCE=0      # webcam; or a video file, or an rtsp:// address
uv run uvicorn queuesight.api:app --port 8302
```

In PowerShell, use `$env:QUEUESIGHT_SOURCE = "0"`. Open <http://localhost:8302> and draw a queue and a counter.

## How it works

```mermaid
flowchart LR
    V[Camera] -->|newest picture only| D[D-FINE finds people]
    D --> T[Tracker keeps one id per person]
    T --> A[Visits to zones]
    A --> E[(Events in SQLite)]
    A --> U[Dashboard]
    T --> B[Blur heads, draw timers] --> U
```

**Tracking.** A detector says where people are, not who is who. The [tracker](queuesight/tracker.py) predicts each person's next position with a Kalman filter and matches predictions to new boxes with the Hungarian algorithm. Confident boxes are matched first. Weak boxes, often people half hidden behind others, may continue a track but never start one.

**Visits instead of ids.** Trackers lose people, and one ten-minute wait then becomes three short ones. A [visit](queuesight/analytics.py) survives short losses, and is handed to a new track that appears where the lost person stood. The next customer in line also steps into that place, so only a track that has just appeared can take over.

**Newest picture only.** Detection is slower than the camera. Pictures nobody had time for are dropped; queueing them would put the dashboard further behind every minute.

## Results

Measured on the three MOT17 videos with a fixed camera, with the official [TrackEval](https://github.com/JonathonLuiten/TrackEval) metrics. The detector is trained on COCO and was not tuned on these videos.

| Tracker | Pictures per second | HOTA | IDF1 | MOTA | Id switches |
| --- | --- | --- | --- | --- | --- |
| Strong boxes only | 10.0 | 0.416 | 0.500 | 0.387 | 204 |
| Strong boxes only | 5.0 | 0.410 | 0.500 | 0.375 | 181 |
| Strong boxes only | 2.5 | 0.397 | 0.480 | 0.346 | 136 |
| With weak boxes | 10.0 | 0.440 | 0.527 | 0.368 | 210 |
| With weak boxes | 5.0 | 0.432 | 0.519 | 0.376 | 180 |
| With weak boxes | 2.5 | 0.421 | 0.513 | 0.366 | 127 |

Two and a half pictures per second are almost as good as ten, so a CPU is enough. The detector needs 239 ms per picture on a Ryzen 7 5825U; the whole application ran at about 3 pictures per second.

What the product needs is not a tracking score but correct times and counts. An area in the middle of each video was treated as a waiting zone, at 5 pictures per second:

| Video | Person height | IDF1 | People in area | Count error | True mean stay | Without hand-over | With hand-over |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MOT17-02 | 102 px | 0.338 | 26.5 | 10.3 | 10.3 s | 4.2 s | 6.8 s |
| MOT17-04 | 171 px | 0.583 | 6.1 | 1.7 | 8.3 s | 7.7 s | 8.4 s |
| MOT17-09 | 285 px | 0.538 | 4.9 | 1.1 | 3.5 s | 2.9 s | 5.1 s |

- **Camera distance decides.** In MOT17-02, a wide square, people are small and cover each other, and the count is wrong by ten. This setup needs people of roughly 170 pixels or more.
- **Hand-over helps where people stay and hurts where they stream past.** In MOT17-09 it joins strangers who walk through the same spot. A queue is the first case, but no public video of a real bank queue was available to prove it.
- **The smaller model was not worth it.** D-FINE-nano takes 97 ms, but its best IDF1 was 0.30 against 0.53, even with its own threshold.

The tracker's thresholds were chosen by looking at these same videos, so expect slightly lower numbers elsewhere.

## Known limits

- Two people who stand close together may share one box, and a tree or a coat can be taken for a person.
- A person who leaves the picture and comes back starts a new wait. Recognizing them would need appearance features, which also makes the system more intrusive.
- Heads are blurred on detected people only. Someone the detector misses is not blurred.
- One process handles one camera. There are no user accounts, so do not expose the port.

## Working on the code

```sh
uv run pytest
uv run ruff check .
```

The tests use a synthetic video and need no downloads. To repeat the measurements:

```sh
uv run python -m queuesight.download --benchmark
uv run python -m eval.detect dfine-s MOT17-02 MOT17-04 MOT17-09
uv run python -m eval.tracking
uv run python -m eval.make_clip MOT17-04        # makes data/demo.mp4 for the dashboard
```
