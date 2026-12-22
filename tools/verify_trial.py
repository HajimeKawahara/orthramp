"""Verify the archived CPU test run with the optional MCEG reader."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from mceg.trial import Start
from mceg.trial_cli import main as trial_cli


def main():
    root = Path(__file__).resolve().parents[1]
    records = root / "mceg/evidence/cpu-tests"
    start = Start.model_validate_json((records / "start.json").read_bytes())
    # MCEG requires the original ID as the directory name in a live store.
    with TemporaryDirectory() as store:
        trial = Path(store) / "trials" / start.trial_id
        trial.mkdir(parents=True)
        for name in ("start.json", "finish.json"):
            copyfile(records / name, trial / name)
        return trial_cli(
            ["verify", start.trial_id, "--store", store, "--work", str(root)]
        )


if __name__ == "__main__":
    raise SystemExit(main())
