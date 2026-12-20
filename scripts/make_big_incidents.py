"""Generate workspace/incidents-big/: 200 fake incident reports for the Week 4 "big" experiment.

Why this exists (Week 4): with 40 files (~80k tokens), one agent and a team
both scored 3/3, and the team only cost more. This folder is 5x bigger
(~400k tokens), to find out where a team starts to pay off:

  - one agent has to hold ~400k tokens and re-read them on every later call,
    and Haiku 5.5 charges 5x more per token once one call's prompt passes 100k
  - each worker only ever holds its own small slice

The reports look exactly like workspace/incidents/ (same generator), with IDs
INC-3001 to INC-3200 so they can't be mixed up with the 40 originals.
Deterministic (fixed seed): re-running gives the same files.

    python scripts/make_big_incidents.py

It also prints the answer key for eval tasks 21-23. tests/test_big_incidents.py
re-checks that key against the files, so the eval can't drift from the data.
"""

from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_incidents import report  # noqa: E402  (same report layout as the 40 originals)

OUT = Path(__file__).resolve().parent.parent / "workspace" / "incidents-big"
SEED = 4007
FIRST_ID, COUNT = 3001, 200


def main() -> None:
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    for inc in range(FIRST_ID, FIRST_ID + COUNT):
        (OUT / f"INC-{inc}.md").write_text(report(rng, inc, None), encoding="utf-8")
    print(f"wrote {COUNT} files to {OUT}")

    key = answer_key(OUT)
    print(f"most downtime: {key['top_service']} with {key['top_service_minutes']} minutes "
          f"(runner-up {key['second_service_minutes']})")
    print(f"SEV1 reports:  {key['sev1']}")
    print(f"top resolver:  {key['top_resolver']} with {key['top_resolver_count']} "
          f"(runner-up {key['second_resolver_count']})")


def field(text: str, name: str) -> str:
    for line in text.splitlines():
        if line.startswith(f"- {name}: "):
            return line.split(": ", 1)[1].strip()
    raise ValueError(f"no '{name}' line")


def answer_key(folder: Path) -> dict:
    """The true answers, computed by plain Python from the files themselves."""
    downtime: Counter[str] = Counter()
    resolvers: Counter[str] = Counter()
    sev1 = 0
    for p in sorted(folder.glob("INC-*.md")):
        text = p.read_text(encoding="utf-8")
        downtime[field(text, "Service")] += int(field(text, "Downtime (minutes)"))
        resolvers[field(text, "Resolved by")] += 1
        sev1 += field(text, "Severity") == "SEV1"
    (s1, m1), (_, m2) = downtime.most_common(2)
    (r1, c1), (_, c2) = resolvers.most_common(2)
    return {"top_service": s1, "top_service_minutes": m1, "second_service_minutes": m2,
            "sev1": sev1, "top_resolver": r1, "top_resolver_count": c1, "second_resolver_count": c2}


if __name__ == "__main__":
    main()
