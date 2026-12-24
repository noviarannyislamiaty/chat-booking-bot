"""Regenerate the seeded synthetic data files in data/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from booking_bot.datagen import write_all  # noqa: E402

if __name__ == "__main__":
    print(write_all())
