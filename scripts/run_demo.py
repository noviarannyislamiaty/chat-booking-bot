"""Run the full demo and write all results to outputs/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from booking_bot.demo import main  # noqa: E402

if __name__ == "__main__":
    import json
    m = main()
    print(json.dumps({k: m[k] for k in ("intent", "scripted_dialogues", "webhook_statuses", "runtime_seconds")}, indent=2))
    for s in m["simulation_sweep"]:
        print(f"typo={s['typo_rate']} offscript={s['offscript_rate']}: success={s['task_success_rate']} "
              f"turns={s['avg_turns_all']} fallback_turns={s['fallback_turn_rate']}")
