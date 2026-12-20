from typing import List, Dict
import math

SIGNS = [
    "HELLO", "THANK YOU", "PLEASE", "SORRY", "YES", "NO", "HELP",
    "STOP", "GOOD", "BAD", "I LOVE YOU", "OK", "PEACE",
    "ONE", "TWO", "THREE", "FOUR", "FIVE",
    "GOOD BYE", "GOOD MORNING", "NICE MEET YOU", "HOW YOU",
    "SEE YOU LATER", "WELCOME"
]


def distance(a, b):
    return math.sqrt(
        (a["x"] - b["x"]) ** 2
        + (a["y"] - b["y"]) ** 2
        + (a.get("z", 0.0) - b.get("z", 0.0)) ** 2
    )


def angle(a, b, c):
    """Angle ABC in degrees."""
    ba = (a["x"] - b["x"], a["y"] - b["y"], a.get("z", 0.0) - b.get("z", 0.0))
    bc = (c["x"] - b["x"], c["y"] - b["y"], c.get("z", 0.0) - b.get("z", 0.0))
    mag_a = math.sqrt(sum(v * v for v in ba))
    mag_c = math.sqrt(sum(v * v for v in bc))
    if mag_a < 1e-6 or mag_c < 1e-6:
        return 0.0
    dot = sum(x * y for x, y in zip(ba, bc))
    value = max(-1.0, min(1.0, dot / (mag_a * mag_c)))
    return math.degrees(math.acos(value))


def finger_extended(points, mcp, pip, dip, tip):
    """More stable than wrist-distance-only detection, especially at angles."""
    wrist = points[0]
    straight = angle(points[mcp], points[pip], points[dip]) > 145 and angle(
        points[pip], points[dip], points[tip]
    ) > 145
    long_enough = distance(points[tip], wrist) > distance(points[pip], wrist) * 1.06
    return straight and long_enough


def thumb_extended(points):
    wrist = points[0]
    straight = angle(points[2], points[3], points[4]) > 145
    long_enough = distance(points[4], wrist) > distance(points[3], wrist) * 1.05
    return straight and long_enough


def classify_one_hand(p):
    f = {
        "thumb": thumb_extended(p),
        "index": finger_extended(p, 5, 6, 7, 8),
        "middle": finger_extended(p, 9, 10, 11, 12),
        "ring": finger_extended(p, 13, 14, 15, 16),
        "pinky": finger_extended(p, 17, 18, 19, 20),
    }

    n = sum(f.values())

    # I LOVE YOU: thumb + index + little finger extended.
    if f["thumb"] and f["index"] and f["pinky"] and not f["middle"] and not f["ring"]:
        return "I LOVE YOU", 0.92

    # OK: thumb and index tips close together while other fingers are extended.
    thumb_index_gap = distance(p[4], p[8])
    palm_scale = max(distance(p[0], p[9]), 0.05)
    if thumb_index_gap / palm_scale < 0.42 and f["middle"] and f["ring"] and f["pinky"]:
        return "OK", 0.90

    # Thumbs up / thumbs down.
    if f["thumb"] and not any(f[k] for k in ("index", "middle", "ring", "pinky")):
        if p[4]["y"] < p[0]["y"] - 0.08:
            return "GOOD", 0.90
        if p[4]["y"] > p[0]["y"] + 0.08:
            return "BAD", 0.90
        return "GOOD", 0.82

    # Count-style static hand shapes.
    if n == 0:
        # A closed fist is intentionally not labelled YES because YES is a movement sign.
        return "FIST", 0.90
    if f["index"] and not f["middle"] and not f["ring"] and not f["pinky"]:
        return "ONE", 0.93
    if f["index"] and f["middle"] and not f["ring"] and not f["pinky"]:
        return "TWO", 0.93
    if f["index"] and f["middle"] and f["ring"] and not f["pinky"]:
        return "THREE", 0.93
    if not f["thumb"] and f["index"] and f["middle"] and f["ring"] and f["pinky"]:
        return "FOUR", 0.93
    if n == 5:
        return "FIVE", 0.95

    # A partial open hand is still useful feedback instead of UNKNOWN.
    return f"{n} FINGERS", 0.65


def predict(landmarks: List[Dict[str, float]], hand_count: int = 1) -> Dict:
    if hand_count >= 2:
        return {"sign": "TWO HANDS DETECTED — TRAIN SIGN", "confidence": 0.35}
    if not landmarks or len(landmarks) < 21:
        return {"sign": "NO HAND", "confidence": 0.0}

    p = landmarks[:21]
    sign, confidence = classify_one_hand(p)
    return {"sign": sign, "confidence": confidence}
