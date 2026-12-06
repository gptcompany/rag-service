"""Il check richiesto «ubuntu-latest / py3.11» nasce da ci.yml su ogni PR, anche di sole docs (F-1019)."""

from pathlib import Path

import yaml

CI = Path(__file__).parents[1] / ".github/workflows/ci.yml"


def test_required_check_runs_on_every_pull_request():
    # Con un filtro sui path una PR di sole docs non produce il check richiesto e resta BLOCKED.
    on = yaml.safe_load(CI.read_text(encoding="utf-8"))[True]
    assert not {"paths", "paths-ignore"} & set(on["pull_request"])
