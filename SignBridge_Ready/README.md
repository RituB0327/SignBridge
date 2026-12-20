# SignBridge — ISL Sequence Recognition

SignBridge is a student-friendly Indian Sign Language communication prototype.

## What changed in this version

The old recognizer tried to infer meanings such as HELP or THANK YOU from a single frame. That caused outputs like `2 FINGERS` and repeated random words.

This version uses a **temporal sequence model** in the browser:

- MediaPipe Hands extracts 21 landmarks for up to two hands.
- The app keeps a short sequence of frames rather than one frame.
- Hand shape, hand position and movement are compared across the sequence.
- You record real examples of the ISL signs you want to recognize.
- The trained examples are stored in your browser's local storage.
- Recognition is conservative: an uncertain sequence is shown as `UNCERTAIN` instead of inventing a sign.
- Basic static shapes such as ONE, TWO, THREE, FOUR, FIVE, GOOD, BAD and I LOVE YOU remain available as a fallback.

## Run

```cmd
cd Desktop\SignBridge_Ready
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000

## Train HELP, THANK YOU, GOOD BYE, etc.

1. Enable the camera.
2. Scroll to **Personal ISL AI Trainer**.
3. Select a sign, for example `HELP`.
4. Click **Record example**.
5. Perform the real ISL movement naturally for about 2.8 seconds.
6. Repeat 3–5 times from slightly different speeds/positions.
7. Test the sign in the live translator.

The browser stores up to 8 examples per sign. To retrain a sign, simply record more examples. To start over, use **Clear my trained signs**.

## Important

This is a personalized sequence-learning prototype, not a medically/legal certified translator and not a claim that a generic static hand-shape rule represents ISL. For a production-grade ISL system, replace the browser nearest-neighbour model with a larger, professionally annotated ISL video dataset and a validated sequence model.


## One-hand and two-hand recognition update

- MediaPipe is configured to detect up to two hands.
- The AI Trainer stores sequence examples in this browser's local storage. Record 3–5 examples for each sign; keep both hands visible when training a two-hand sign.
- Added training labels and learning cards for HELP, STOP, MORE, BOOK, SCHOOL, WANT, MAYBE, GAME, NAME and LEARN.
- Sentence output now uses stable-frame voting and adds a gesture once per continuous pose. Briefly lower/remove your hands before repeating the same sign.
- This is a student prototype, not a validated general-purpose ISL translator. Gesture descriptions and regional ISL variants should be checked with an ISL instructor or Deaf ISL users.

### Run on Windows

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000 in Chrome and allow camera access. The MediaPipe browser scripts require an internet connection on first load.
