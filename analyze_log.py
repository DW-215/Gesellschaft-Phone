import sys
from pathlib import Path

import pandas as pd

# webcam_yolo.py writes one sample per second
SAMPLE_SECONDS = 1.0
# From this smoothed score on, a second counts as distracted
DISTRACTION_THRESHOLD = 50.0
# Thresholds for the time shares of the smoothed score
SCORE_LEVELS = (25.0, 50.0, 75.0)


def load_log(path=None):
    """Load the distraction log CSV file. If no path is given, the most recent distraction_log_*.csv file in the current directory is used."""
    if path is None:
        files = sorted(Path(".").glob("distraction_log_*.csv"))
        if not files:
            raise FileNotFoundError("Keine distraction_log_*.csv gefunden")
        path = files[-1]
    return pd.read_csv(path), Path(path)


def longest_block(log, mask):
    """Return the longest contiguous block of True values in the given mask, along with its start and end times and duration in seconds."""
    runs = mask.ne(mask.shift(fill_value=False)).cumsum()
    blocks = log[mask].groupby(runs[mask])
    if blocks.ngroups == 0:
        return None
    block = max(blocks, key=lambda item: len(item[1]))[1]
    return (
        block["elapsed_seconds"].iloc[0],
        block["elapsed_seconds"].iloc[-1],
        len(block) * SAMPLE_SECONDS,
    )


def main():
    """Analyze a distraction log CSV file and print statistics to the console."""
    # TODO return necessary data for plotting
    # also rename this method then
    path = sys.argv[1] if len(sys.argv) > 1 else None
    log, csv_path = load_log(path)

    rows = len(log)
    face = log["face_detected"] == 1
    phone = log["phone_detected"] == 1
    raw = log["score_raw"].dropna()
    smoothed = log["score_smoothed"]
    attentive = face & (smoothed < DISTRACTION_THRESHOLD)
    distracted = face & (smoothed >= DISTRACTION_THRESHOLD)
    no_face = face

    def count(mask):
        return int(mask.sum())

    def share(mask):
        return 100 * mask.sum() / rows

    def seconds(mask):
        return count(mask) * SAMPLE_SECONDS

    print(f"Datei: {csv_path.name}")
    print(f"Messwerte: {rows} ({rows * SAMPLE_SECONDS:.0f} s, je {SAMPLE_SECONDS:.0f} s)")
    print()
    print("Gesicht erkannt (face_detected)")
    print(f"  erkannt: {count(face)} ({share(face):.1f} %), ohne Gesicht: {count(no_face)} ({share(no_face):.1f} %)")
    print()
    print("Score roh (score_raw)")
    print(f"  Mittel {raw.mean():.1f}, Median {raw.median():.1f}, Std {raw.std():.1f}, max {raw.max():.1f}")
    print()
    print("Score geglättet (score_smoothed)")
    print(f"  Mittel {smoothed.mean():.1f}, max {smoothed.max():.1f}")
    for level in SCORE_LEVELS:
        above = face & (smoothed >= level)
        print(f"  über {level:.0f}: {seconds(above):.0f} s ({share(above):.1f} %)")
    print()
    print("Handy erkannt (phone_detected)")
    print(f"  erkannt: {count(phone)} ({share(phone):.1f} %), {seconds(phone):.0f} s")
    print()
    print(f"Aufteilung bei Score-Schwelle {DISTRACTION_THRESHOLD:.0f}")
    for label, mask in (("aufmerksam", attentive), ("abgelenkt", distracted), ("ohne Gesicht", no_face)):
        print(f"  {label}: {seconds(mask):.0f} s ({share(mask):.1f} %)")
    print()
    print("Gleichzeitigkeit Handy + hoher Score")
    together = phone & (smoothed >= DISTRACTION_THRESHOLD)
    print(f"  {seconds(together):.0f} s ({share(together):.1f} %)")
    block = longest_block(log, together)
    if block is not None:
        start, end, duration = block
        print(f"  längster Block: {duration:.0f} s von {start:.1f} s bis {end:.1f} s")


if __name__ == "__main__":
    main()
