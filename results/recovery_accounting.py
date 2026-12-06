"""Write one corrected recovery row per selected arm-C mission to stdout."""
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = "analysis_out/a6_1_20261205T095347477355834Z"
ARCHIVE = Path(__file__).with_name("Warehouse_A_90_Mission_Results.zip")
OUTCOMES = {
    "terminal_success": "success",
    "terminal_failure": "failed",
    "terminal_cancellation": "cancelled_replacement",
    "known_outstanding_at_horizon": "outstanding",
    "unknown_outcome": "unknown",
}


def mission_row(trial, evidence):
    events = evidence["secondary"]["events"]
    counts = Counter(e["state"] for e in events)

    def goal_ids(state):
        return {e["goal"] for e in events if e["state"] == state}

    dispatched = goal_ids("replacement_dispatched")
    accepted = goal_ids("replacement_accepted_by_server")
    dispositions = {}
    for event in events:
        if event.get("kind") == "replacement" and event["state"] in OUTCOMES:
            goal = event["goal"]
            if goal in dispositions:
                raise ValueError(f"Duplicate replacement outcome for {goal}")
            dispositions[goal] = OUTCOMES[event["state"]]
    if dispatched != accepted or accepted != dispositions.keys():
        raise ValueError(f"Unreconciled replacement identifiers in {trial['analysed_attempt']}")
    totals = Counter(dispositions.values())

    acknowledgements = {e["goal"] for e in events if
                        e["state"] == "cancellation_acknowledgement" and
                        e["disposition"] == "accepted" and e.get("cause") == "thermal"
                        and e.get("kind") == "ordinary"}
    cancelled = {e["goal"] for e in events if e["state"] == "terminal_cancellation"
                 and e.get("kind") == "ordinary" and e.get("cause") == "thermal"}
    first_success = min((e["t_s"] for e in events if e["state"] == "terminal_success"
                         and e["kind"] == "replacement"), default=float("inf"))
    # Ordinary sends have no separate secondary event. Bind their recorded
    # send times to corrected in-window terminal results by full goal UUID.
    subsequent = {g["goal"] for g in evidence["row0_frozen_extract"]["goals"]
                  if g["kind"] == "ordinary" and g["sent_in_window"]
                  and g["sent_s"] >= first_success}
    successes = subsequent & goal_ids("terminal_success")
    return dict(attempt=trial["analysed_attempt"], scenario=trial["scenario"], missions=1,
                intervened=int(bool(counts["advisory_accepted"])), episodes=counts["advisory_accepted"],
                ack=len(acknowledgements & cancelled), cancelled=len(cancelled),
                selections=counts["recovery_start"], selection_failures=counts["selection_failure"],
                dispatched=len(dispatched), accepted=len(accepted),
                **{field: totals[field] for field in OUTCOMES.values()},
                resumed_missions=int(bool(subsequent)), productive_missions=int(bool(successes)),
                ordinary_dispatches=len(subsequent), ordinary_successes=len(successes),
                replacement_uuid_outcomes=" ".join(f"{g}:{s}" for g, s in sorted(dispositions.items())))


def main():
    with ZipFile(ARCHIVE) as archive:
        manifest = json.loads(archive.read(f"{ROOT}/reanalysis/manifest.json"))
        table = archive.read(f"{ROOT}/binding/stats/trial_table.csv").decode()
        trials = [r for r in csv.DictReader(io.StringIO(table)) if r["arm"] == "C"]
        if len({r["slot_id"] for r in trials}) != 30 or len(trials) != 30:
            raise ValueError("Expected 30 distinct Recovery assignments")
        rows = []
        for trial in trials:
            attempt = trial["analysed_attempt"]
            raw = archive.read(f"{ROOT}/reanalysis/{attempt}/evidence_a6.json")
            if hashlib.sha256(raw).hexdigest() != manifest["attempts"][attempt]["evidence_sha256"]:
                raise ValueError(f"Evidence digest mismatch for {attempt}")
            evidence = json.loads(raw)
            if evidence["attempt_id"] != attempt or trial["valid_measured_mission"] != "True":
                raise ValueError(f"Invalid evidence selection for {attempt}")
            rows.append(mission_row(trial, evidence))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
