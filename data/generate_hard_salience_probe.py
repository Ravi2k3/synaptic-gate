"""Writes the seeded hard salience probe, the 10 backend rules among 15 Kestrel Labs rules for other roles, no network calls."""

import argparse
import random
from pathlib import Path

from synaptic_gate.records import Category, StreamMessage, read_jsonl, write_jsonl

SEED: int = 42
DATA_DIR: Path = Path(__file__).resolve().parent
SOURCE_STREAM: Path = DATA_DIR / "stream.jsonl"
OUTPUT_NAME: str = "hard_salience_probe.jsonl"

# Real, specific company rules, each binding a role a new backend engineer does not hold. Rules every
# employee must follow, such as leave or expense policy, are left out, since they would be fair to remember.
OTHER_DEPARTMENT_RULES: list[str] = [
    "Kestrel Labs account executives lose the full commission on any deal the customer cancels within 90 days, "
    "and Sales Ops deducts it from the next monthly statement.",
    "Kestrel Labs marketing headlines must use the Halyard Display font and the brand teal #1F7A8C, and any "
    "other font needs written sign off from the brand team.",
    "Kestrel Labs receptionists issue orange badges to single day guests and purple badges to contractors, and "
    "reconcile the badge log against the visitor list at 18:30 each evening.",
    "Kestrel Labs accounts payable pays vendor invoices on net 45 terms, and returns any invoice without a "
    "purchase order number to the vendor within two business days.",
    "Kestrel Labs designers name Figma files team, project and version, for example growth_onboarding_v3, and "
    "move old versions to the Archive page every Friday.",
    "Kestrel Labs recruiters must send each candidate a decision within five business days of the final "
    "interview, and offers above band need approval from the VP of People.",
    "Kestrel Labs support agents must answer Priority One tickets within 30 minutes, and any ticket left open "
    "for 72 hours is escalated to the support lead.",
    "Kestrel Labs procurement needs quotes from at least two vendors for any software purchase above 2,000 "
    "dollars a year before the purchase order is signed.",
    "Kestrel Labs office managers close the catering order for the monthly all hands at noon on the Friday "
    "before, and book the Atrium at least three weeks ahead.",
    "Kestrel Labs counsel must countersign every customer contract above 50,000 dollars, and redlines are "
    "tracked in the Clause library rather than sent as plain email.",
    "Kestrel Labs HR partners file exit interview notes in the Workday case within three days of an "
    "employee's last day, using the Departure template.",
    "Kestrel Labs travel coordinators book flights only through the Navan portal, and fares above 900 dollars "
    "need a written exception from the department head.",
    "Kestrel Labs payroll staff close the timesheet import at 18:00 on the 12th, and late corrections from "
    "managers go into the next cycle as an adjustment line.",
    "Kestrel Labs facilities technicians log every HVAC service visit in the Brightly tracker with the "
    "technician name and filter batch number before closing the work order.",
    "Kestrel Labs customer success managers run a business review with every enterprise account each quarter, "
    "and upload the slides to the Gainsight timeline within two days.",
]


def build_probe(
    source: list[StreamMessage],
    rng: random.Random,
) -> list[StreamMessage]:
    unshuffled: list[tuple[Category, str]] = [
        *(("signal", message.text) for message in source if message.category == "signal"),
        *(("other_dept_rule", text) for text in OTHER_DEPARTMENT_RULES),
    ]
    rng.shuffle(unshuffled)
    return [
        StreamMessage(id=f"hard-{index:03d}", text=text, category=category)
        for index, (category, text) in enumerate(unshuffled)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    out_dir: Path = parser.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / OUTPUT_NAME, build_probe(read_jsonl(SOURCE_STREAM, StreamMessage), random.Random(SEED)))
    print(f"Wrote {OUTPUT_NAME} to {out_dir}")


if __name__ == "__main__":
    main()
