"""Project launcher. Run from the repo root through ./b8 (the pinned booster_mjlab env)."""
import sys

COMMANDS = {"train", "play", "list", "check"}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit("Usage: ./b8 {train|play|list|check} [task and CLI args]")
    command = sys.argv.pop(1)
    import booster8
    supported = ("Mjlab-Velocity-Flat-Booster-K1", *booster8.TASK_IDS)
    if command in {"train", "play"} and (len(sys.argv) < 2 or sys.argv[1] not in supported):
        raise SystemExit("Choose a supported task: " + ", ".join(supported))
    if command == "train":
        from booster_mjlab.scripts.train import main as entry
    elif command == "play":
        from booster_mjlab.scripts.play import main as entry
    elif command == "list":
        from mjlab.tasks.registry import list_tasks
        for task in supported:
            assert task in list_tasks(), task
            print(task)
        return
    else:
        from booster8.check import main as entry
    entry()


if __name__ == "__main__":
    main()
