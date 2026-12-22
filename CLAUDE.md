# PalmCards

A gesture-controlled rehearsal mirror for words you have to say out loud. The user uploads their notes, the notes float beside their mirrored webcam image, they rehearse aloud, and PalmCards measures each take (pace, fillers, pauses, pitch and loudness range, gaze, hands, posture) and sets the takes side by side, so the speaker can see how one take compares with the last, with one coaching point per take: what went well, what to work on, what to practise next.

Full design note: https://claude.ai/artifact/2mB94zAhFAKUNK7GnCsqSc (written when PalmCards judged delivery marks; that part is out of date: marks were removed on 2026-09-26, see "Delivery marks (removed)" in `docs/spec.md`)

## Where the detail is

`docs/spec.md` holds the full behaviour spec. It is long, so read only the section you need, and read it before you change that behaviour.

| Before you change | Read |
| --- | --- |
| Colours, type, panels, zones, the notch teleprompter, hint wording | `docs/spec.md`, "Look and layout" |
| Libraries, engines, models | `docs/spec.md`, "Stack" |
| Gestures, Prepare, Rehearse, Review, keys, preferences, pose thresholds, motion | `docs/spec.md`, "Modes and gestures" |
| Recording, analysis, the clock, notes revisions | `docs/spec.md`, "Session files" |
| The session folder's file formats | the `session-files` skill |
| Why something is the way it is | `docs/implementation-progress.md` |

## Hard constraints

- Single local Python desktop app on a MacBook Air (Apple silicon). No browser, no backend, no database.
- Python 3.12 (the lock file needs 3.12; newer versions may not have mediapipe wheels).
- Input is uploaded files only: `.txt`, `.md`, `.docx`, and slides as `.pdf` (see "Slides" in `docs/spec.md`). No typing inside the app. Legacy `.doc` is not supported. Two things in the file are not part of the talk (`notes.build_notes`): a line of its own `Time: 3:00` (or `Target:` / `Length:`) is the target length (`Notes.target_s`), and a section headed `Questions` (or `Q&A`, `Likely questions`) holds the practice questions for the Q&A round, one per sentence (`Notes.questions`).
- After a file is opened, everything is controlled by hand gestures.
- The LLM is only called when the user explicitly asks by gesture. It never rewrites notes on its own.
- Feedback is measured, then coached one point at a time: pace, fillers, pauses, restarts, pitch and loudness range, gaze, hands and posture, each with what it rests on (None + reason where there is too little); the coach card (`palmcards/coach.py`) says one thing that went well, one thing to work on and what to practise next, built only from those measures (the speaker rehearses a pitch and wants a next step). One point per take, never a report; the take table itself stays neutral (a plain signed CHANGE). No accent correction.

## Easy to break

- Flip the frame once, at capture, and do all hit-testing in the flipped space.
- During a take, the held OK sign is the only gesture command. Every other hand movement is data about the speaker, so it must never trigger anything.
- A tap or a pinch acts on what was pointed at before the fingers moved, because the fingertip sinks as it curls.
- Dials and stretch are relative to the value when the control appears, so nothing jumps.
- The audio callback and the frame loop never wait on disk, a model or the network. They hand work to bounded queues.
- All times (gesture log, trace, takes, words) are seconds since the app started.
- A measure with too little data shows as "-" with its reason saved, never as zero.
- An edit makes a new notes revision. It never changes the imported file.

## How to work in this repo

- Build one stage at a time. Finish, run, commit, then move on.
- Pure logic (`notes.py`, `align.py`, `metrics.py`, `review.py`, `knob.py`) gets unit tests with pytest; the voice metric uses synthetic audio (tones gliding up and down, `tests/synth.py`). Camera and gesture code is tested by running the app; the user will report what they see or share screenshots.
- Smoothness: a frame over `BODY.late_ms` (45 ms) writes a `slow_frame` line to the gesture log with its stage times, and a garbage collection of 5 ms or more a `gc` line (`main.GcWatch`; everything loaded before the first frame is `gc.freeze()`d). Text re-draws reuse kept glyph masks (`render._MASKS`), and the notes are drawn once off screen behind the loading card (`main.warm_overlay`).
- Gesture regression: `samples/gestures/*.json` are stretches of `main.py --trace` recordings (MediaPipe hand landmarks only, no video) with what the app recognised live. `tests/test_gesture_replay.py` replays them through `ModeMachine` and must reproduce it; `python -m palmcards.replay` prints the same check. Samples marked `known_issue` are strict expected failures that document a bug until it's fixed (no sample is marked now). New samples: record with `--trace`, add the window to `SEGMENTS` in `scripts/cut_gesture_samples.py`, run it (it also copies the log's `ring_nodes` lines into the sample's `inputs`, which the replay gives back to the grammar); a recording made before a behaviour existed goes in `FROM_REPLAY` with the reason, and its grammar entries come from the replay, checked by eye against the log; the log's `focus_hold` lines become `inputs` too, except the grammar's own releases; a segment whose poses flip a frame when rounded to whole pixels keeps 0.1 px, in `PRECISE` with the reason). Never commit video.
- Keep camera/gesture code runnable standalone (`python -m palmcards.gestures` shows a debug view with landmarks and the detected gesture name).
- Speech runs offline on recorded sessions: `python -m palmcards.speech sessions/<run>` (transcribe, measure and report; takes with a transcript but no metrics get them; `--realign` re-aligns and re-measures saved transcripts without Whisper or pyin, for tuning `ALIGN` and `METRICS`) and `python -m palmcards.player sessions/<run> [--take N]` (hear a take with the notes highlighted as they're said).
- Live recognition (6b) is benchmarked offline: `python scripts/bench_live.py sessions/<run> --take N [--model REPO] [--step S] [--where thread|process] [--camera SECONDS] [--json OUT]` replays a take in real time and reports live-word lag, wrong section jumps, sentence tracking and (with `--camera`) the frame rate; `--rescore OUT.json` re-scores saved runs after tuning `FOLLOW`.
- The face and pose budget (milestone 7) is benchmarked on the camera: `python scripts/bench_vision.py [sessions/<run> --take N] [--seconds S] [--configs ...] [--json OUT]` runs the take-time load (hands every frame, the live follow replaying a take, a recording to a temporary folder) with Face Landmarker and Pose Landmarker at several frame strides, and reports frame rate, frame times, tracker latencies and a gate per setting. Sit in front of the camera as for a take while it runs. `--video` adds recording the frames (the app's video writer) to that load; dropped video frames fail the gate.
- Environment: `requirements.lock.txt` holds the tested versions (regenerate with `uv pip freeze --color never`); model revisions are pinned in `config.py` (Whisper) and `scripts/download_models.py` (MediaPipe, with SHA-256). Data lives where `palmcards/paths.py` says (`PALMCARDS_DATA` overrides; tests always use temporary folders). `pytest` is headless; hardware checks follow `docs/hardware-smoke-test.md`. Accuracy claims need labelled takes (`docs/evaluation.md`, `scripts/evaluate.py`); gaze is checked against prompted takes (`main.py --gaze-check`, then `scripts/evaluate.py --gaze RUN [--sweep]`); every take's metrics as a table: `scripts/evaluate.py --table [RUN ...] [--csv OUT]` (a row per take, a `missing` column saying why a value is empty); alignment performance: `scripts/profile_align.py`. `scripts/ux_screens.py SOURCE ...` replays a recorded `--trace` run or a gesture sample headlessly through the real app, on a still background, and saves a PNG at every state or hint change (`--samples` does every gesture sample).
- macOS needs Camera and Microphone permission for the terminal app running Python (System Settings > Privacy & Security).

## Milestones

Milestones 1-9 (mirror, notes, hands, rehearse, speech, review, follow, metrics, edit gestures + LLM, export) are done; their history and every later change are in `docs/implementation-progress.md` and `git log`. Delivery marks were removed on 2026-09-26 (see "Delivery marks (removed)" in `docs/spec.md`).

<!-- claude-reflect: learned rules (saved from the band; edit freely) -->
## Learned rules
- Enable video recording by default for takes, since users want to watch their own takes.
<!-- end claude-reflect -->
