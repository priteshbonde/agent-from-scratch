"""Generate workspace/incidents/: 40 fake incident reports, ~4.5k chars each.

Why this exists (Week 2): the Week 1 workspace files are ~100 characters, so the
agent's context never grows and there is nothing to manage. These files are big
enough that following a chain of 8 of them pushes every later model call past
~10k tokens.

Each report names a "Follow-up" incident, so some tasks force the agent to read
one file, find the next ID, read that file, and so on.

Deterministic (fixed seed): re-running gives byte-identical files.

    python scripts/make_incidents.py
"""

from __future__ import annotations

import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "workspace" / "incidents"
SEED = 2026

# The chain the eval tasks use. Order is deliberately not numeric.
CHAIN = [2017, 2031, 2008, 2025, 2003, 2039, 2012, 2021]
CHAIN_DOWNTIME = [42, 18, 95, 7, 63, 120, 31, 54]          # sum = 430
CHAIN_LAST_RESOLVER = "Ingrid Solberg"                      # appears nowhere else

SERVICES = ["billing-api", "auth-service", "search-indexer", "checkout-web",
            "notification-worker", "reporting-db", "image-resizer", "gateway"]
RESOLVERS = ["Asha Kulkarni", "Tom Becker", "Lena Vogel", "Ravi Menon",
             "Sofia Marques", "Daniel Okafor", "Mei Tanaka", "Jonas Berg"]
SEVERITIES = ["SEV1", "SEV2", "SEV3"]
SYMPTOMS = ["p99 latency above 2s", "5xx rate above 4%", "queue depth growing without bound",
            "health checks flapping", "connection pool exhausted", "disk usage at 97%",
            "TLS handshake failures", "cache hit rate dropped to 12%"]
CAUSES = ["a config change rolled out to all regions at once",
          "a missing index on a table that grew 10x in a week",
          "a retry storm after a downstream timeout",
          "an expired certificate on an internal load balancer",
          "a memory leak in a dependency upgraded the day before",
          "a cron job that ran twice because of a daylight-saving bug",
          "a feature flag defaulting to on in production",
          "noisy-neighbour CPU throttling on shared nodes"]
ACTIONS = ["add an alert on the leading metric", "stage config rollouts by region",
           "add a load test to CI", "document the manual failover steps",
           "pin the dependency and add a canary", "automate certificate renewal",
           "add a circuit breaker on the downstream call", "review on-call runbook"]


def follow_ups(rng: random.Random) -> dict[int, int | None]:
    """Map every incident ID to its follow-up ID (or None). The CHAIN is one path;
    every other incident points somewhere else, never into the middle of CHAIN."""
    ids = list(range(2001, 2041))
    nxt: dict[int, int | None] = {}
    for a, b in zip(CHAIN, CHAIN[1:]):
        nxt[a] = b
    nxt[CHAIN[-1]] = None
    others = [i for i in ids if i not in CHAIN]
    rng.shuffle(others)
    # Split the others into a few separate chains of 4-ish, each ending in None.
    for k in range(0, len(others), 4):
        group = others[k:k + 4]
        for a, b in zip(group, group[1:]):
            nxt[a] = b
        nxt[group[-1]] = None
    return nxt


def report(rng: random.Random, inc: int, nxt: int | None) -> str:
    if inc in CHAIN:
        i = CHAIN.index(inc)
        downtime = CHAIN_DOWNTIME[i]
        resolver = CHAIN_LAST_RESOLVER if inc == CHAIN[-1] else rng.choice(RESOLVERS)
    else:
        downtime = rng.randint(5, 150)
        resolver = rng.choice(RESOLVERS)
    service = rng.choice(SERVICES)
    sev = rng.choice(SEVERITIES)
    day = rng.randint(1, 28)
    month = rng.randint(1, 11)
    symptom = rng.choice(SYMPTOMS)
    cause = rng.choice(CAUSES)

    lines = [
        f"# Incident INC-{inc}",
        "",
        f"- ID: INC-{inc}",
        f"- Date: 2026-{month:02d}-{day:02d}",
        f"- Severity: {sev}",
        f"- Service: {service}",
        f"- Downtime (minutes): {downtime}",
        f"- Resolved by: {resolver}",
        f"- Follow-up: {'INC-' + str(nxt) if nxt else 'none'}",
        "",
        "## Summary",
        "",
        f"On-call was paged for {service} after {symptom}. Customers saw errors for "
        f"{downtime} minutes before mitigation. The incident was declared {sev} and "
        f"{resolver} led the response.",
        "",
        "## Timeline (UTC)",
        "",
    ]
    t = rng.randint(0, 600)
    for _ in range(34):
        t += rng.randint(1, 4)
        hh, mm = divmod(t, 60)
        lines.append(
            f"- {hh % 24:02d}:{mm:02d} {rng.choice(['alert', 'note', 'action', 'metric'])}: "
            f"{service} {rng.choice(SYMPTOMS)}; pod-{rng.randint(100, 999)} "
            f"{rng.choice(['restarted', 'drained', 'checked', 'scaled', 'unchanged'])}, "
            f"trace id {rng.getrandbits(48):012x}"
        )
    lines += [
        "",
        "## Root cause",
        "",
        f"The trigger was {cause}. Monitoring caught the symptom but not the cause, "
        f"so the first 10 minutes went to ruling out the database and the network.",
        "",
        "## Action items",
        "",
    ]
    for a in rng.sample(ACTIONS, 4):
        lines.append(f"- [ ] {a} (owner: {rng.choice(RESOLVERS)})")
    return "\n".join(lines) + "\n"


def main() -> None:
    rng = random.Random(SEED)
    nxt = follow_ups(rng)
    OUT.mkdir(parents=True, exist_ok=True)
    for inc in range(2001, 2041):
        (OUT / f"INC-{inc}.md").write_text(report(rng, inc, nxt[inc]), encoding="utf-8")
    print(f"wrote 40 files to {OUT}")


if __name__ == "__main__":
    main()
