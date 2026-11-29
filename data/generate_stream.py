"""Writes the seeded 100 message stream and the two eval sets, with no network calls."""

import argparse
import random
import string
from collections.abc import Callable
from pathlib import Path

from synaptic_gate.records import (
    GeneralQuestion,
    OnboardingQuestion,
    StreamMessage,
    write_jsonl,
)

SEED: int = 42
NOISE_COUNT: int = 45
DEFAULT_OUT_DIR: Path = Path(__file__).resolve().parent

# One message per fictional Kestrel Labs rule, each fact chosen so pretraining cannot supply it.
SIGNAL_MESSAGES: dict[str, str] = {
    "R01": "Kestrel Labs onboarding: production deploys are allowed only on Tuesdays and Thursdays "
    "between 14:00 and 16:00 UTC. Outside that window the deploy bot refuses the release.",
    "R02": "At Kestrel Labs, if production breaks, page the backend on-call in the Slack channel "
    "#kestrel-pager-amber. Never use #general for incidents.",
    "R03": "Kestrel Labs telemetry events may carry only three field types: int64 counters, float32 gauges "
    "and enum strings. The Heron ingest gateway drops any event with a free text field.",
    "R04": "Kestrel Labs resets the staging database, wrenstage, every Wednesday at 03:30 UTC. "
    "Anything you store there is wiped and reseeded from the fixtures.",
    "R05": "Every backend RFC at Kestrel Labs needs approval from both Mirela Ostrander and Tobiah Quill "
    "before any code for it is merged.",
    "R06": "Branch names at Kestrel Labs must follow kl/<ticket number>/<short slug>, for example "
    "kl/4821/fix-retry. CI rejects any other branch name.",
    "R07": "The Talon internal API gateway at Kestrel Labs allows 240 requests per minute per service token. "
    "Going over returns HTTP 429 and locks the token out for 75 seconds.",
    "R08": "At Kestrel Labs, backend service secrets live only in Vault under kv/kestrel/backend/<service name>. "
    "A pre-commit hook blocks any secret placed in a .env file.",
    "R09": "After any SEV2 incident at Kestrel Labs, the incident lead files a postmortem in the Gannet tracker "
    "within 36 hours.",
    "R10": "Pull requests at Kestrel Labs may change at most 400 lines and must pass the Osprey CI check "
    "before review. Bigger changes are split into stacked PRs.",
}

COMMON_SENSE_MESSAGES: list[str] = [
    "Water boils at 100 degrees Celsius at sea level.",
    "Sign at the park entrance: please keep dogs on a leash.",
    "The sun rises in the east and sets in the west.",
    "In Python, lists are zero indexed, so the first element is at index 0.",
    "A week has seven days.",
    "Remember to look both ways before crossing the street.",
    "Ice is frozen water.",
    "A git commit saves a snapshot of your staged changes.",
    "Most people sleep at night and work during the day.",
    "Sign by the pond: no swimming.",
    "HTTP status 404 means the page was not found.",
    "A red traffic light means stop.",
    "Bread goes stale if you leave it out.",
    "JSON stands for JavaScript Object Notation.",
    "Wash your hands before eating.",
    "The Earth orbits the Sun once a year.",
    "Park sign: please put litter in the bins.",
    "A for loop repeats a block of code.",
    "Cats are popular pets.",
    "An umbrella keeps you dry in the rain.",
    "Two plus two equals four.",
    "SQL is used to query databases.",
    "Plants need sunlight and water to grow.",
    "Sign on the bench: wet paint.",
    "Fire is hot.",
    "Restarting a computer often fixes small glitches.",
    "Milk should be kept in the fridge.",
    "A function can return a value to its caller.",
    "Monday comes after Sunday.",
    "Park sign: the gates close at sunset.",
    "Coffee contains caffeine.",
    "Back up important files so you do not lose them.",
    "Fish live in water.",
    "An infinite loop never ends unless something breaks out of it.",
    "Winter is usually colder than summer.",
    "Sign at the playground: children under five must be supervised.",
    "Strong passwords are harder to guess than short ones.",
    "Shoes go on your feet.",
    "In most programming languages, == compares two values.",
    "The moon is often visible at night.",
    "Drink water when you are thirsty.",
    "Comments in code are ignored when the program runs.",
    "Trains run on tracks.",
    "Park sign: please stay on the marked paths.",
    "A keyboard is used for typing.",
]

NAMES: list[str] = ["Odalys", "Bertram", "Yusuf", "Calla", "Ingrid", "Dmitri", "Priya", "Tomasz", "Nkechi", "Haruto"]
STREETS: list[str] = ["5th and Alder", "Mercer Ave", "Old Mill Rd", "Juniper St", "Harbor Blvd", "Kingsway"]
TRAIN_LINES: list[str] = ["Red", "Blue", "Green", "Orange", "Violet"]
CITIES: list[str] = ["Tromso", "Valparaiso", "Gdansk", "Hobart", "Nagpur", "Leeds", "Cusco"]
DRINKS: list[str] = ["oat flat white", "cold brew", "chai latte", "double espresso", "matcha", "americano"]
SIZES: list[str] = ["small", "medium", "large"]
PRODUCTS: list[str] = ["sneakers", "pizza", "phone cases", "yoga mats", "headphones", "plant pots"]
GROCERIES: list[str] = ["limes", "eggs", "rye bread", "tahini", "frozen peas", "kale", "oat milk", "basil"]
STOPS: list[str] = ["Pine Terrace", "Station Square", "Willow Gate", "Market Loop", "Quarry Bend"]
WIND_DIRECTIONS: list[str] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
MONTHS: list[str] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def random_clock(rng: random.Random) -> str:
    return f"{rng.randrange(24):02d}:{rng.randrange(60):02d}"


def random_code(
    rng: random.Random,
    length: int,
) -> str:
    return "".join(rng.choices(string.ascii_uppercase + string.digits, k=length))


def plate_note(rng: random.Random) -> str:
    letters = "".join(rng.choices(string.ascii_uppercase, k=3))
    return f"Plate spotted at the {rng.choice(STREETS)} light: {letters}-{rng.randrange(1000, 10000)}."


def coffee_order(rng: random.Random) -> str:
    return (
        f"Coffee order #{rng.randrange(10000, 100000)}: {rng.choice(SIZES)} {rng.choice(DRINKS)}, "
        f"name on cup '{rng.choice(NAMES)}', ready at {random_clock(rng)}."
    )


def promo_code(rng: random.Random) -> str:
    return (
        f"Promo code {random_code(rng, 8)} gets {rng.randrange(5, 70)}% off {rng.choice(PRODUCTS)} "
        f"until {rng.choice(MONTHS)} {rng.randrange(1, 29)}."
    )


def overheard_trivia(rng: random.Random) -> str:
    return (
        f"Overheard on the {rng.choice(TRAIN_LINES)} line: {rng.choice(NAMES)} says their uncle once counted "
        f"{rng.randrange(100, 5000)} pigeons on one roof in {rng.choice(CITIES)} back in {rng.randrange(1950, 2020)}."
    )


def weather_log(rng: random.Random) -> str:
    return (
        f"Weather log {random_clock(rng)}: {rng.randrange(-5, 38)}C, humidity {rng.randrange(20, 100)}%, "
        f"wind {rng.randrange(0, 60)} km/h {rng.choice(WIND_DIRECTIONS)}, pressure {rng.randrange(980, 1040)} hPa."
    )


def transit_alert(rng: random.Random) -> str:
    return (
        f"Transit alert: bus {rng.randrange(1, 400)}{rng.choice('ABCX')} delayed {rng.randrange(2, 45)} min "
        f"at {rng.choice(STOPS)}, next arrival {random_clock(rng)}."
    )


def parking_receipt(rng: random.Random) -> str:
    return (
        f"Parking receipt {random_code(rng, 10)}, bay {rng.choice(string.ascii_uppercase)}{rng.randrange(1, 90)}, "
        f"paid {rng.randrange(1, 20)}.{rng.randrange(100):02d} at {random_clock(rng)}."
    )


def locker_combo(rng: random.Random) -> str:
    combo = "-".join(str(rng.randrange(40)) for _ in range(3))
    return f"Gym locker {rng.randrange(1, 300)} combo reminder from {rng.choice(NAMES)}: {combo}."


def grocery_list(rng: random.Random) -> str:
    first, second, third = rng.sample(GROCERIES, k=3)
    return (
        f"Grocery list from {rng.choice(NAMES)}: {rng.randrange(2, 13)} {first}, "
        f"{rng.randrange(1, 6)} {second}, {third}, receipt total {rng.randrange(5, 90)}.{rng.randrange(100):02d}."
    )


NOISE_TEMPLATES: list[Callable[[random.Random], str]] = [
    plate_note,
    coffee_order,
    promo_code,
    overheard_trivia,
    weather_log,
    transit_alert,
    parking_receipt,
    locker_combo,
    grocery_list,
]


def build_stream(rng: random.Random) -> list[StreamMessage]:
    # Templates rotate so each kind of junk appears equally often, while the fields stay random.
    noise = [NOISE_TEMPLATES[index % len(NOISE_TEMPLATES)](rng) for index in range(NOISE_COUNT)]
    unshuffled: list[tuple[str, str]] = [
        *(("signal", text) for text in SIGNAL_MESSAGES.values()),
        *(("common_sense", text) for text in COMMON_SENSE_MESSAGES),
        *(("high_entropy_noise", text) for text in noise),
    ]
    rng.shuffle(unshuffled)
    return [
        StreamMessage(id=f"msg-{index:03d}", text=text, category=category)
        for index, (category, text) in enumerate(unshuffled)
    ]


ONBOARDING_QUESTIONS: list[OnboardingQuestion] = [
    OnboardingQuestion(
        id="onb-01",
        rule_id="R01",
        type="direct",
        question="On which days can backend engineers deploy to production at Kestrel Labs?",
        gold_answer="Only on Tuesdays and Thursdays, between 14:00 and 16:00 UTC.",
        expected_keywords=["Tuesday", "Thursday"],
    ),
    OnboardingQuestion(
        id="onb-02",
        rule_id="R01",
        type="applied",
        question="It's Friday morning and CI passed. Can I deploy to production at Kestrel Labs, "
        "and if not, when is the next chance?",
        gold_answer="No. Kestrel Labs deploys only on Tuesdays and Thursdays from 14:00 to 16:00 UTC, "
        "so the next window is Tuesday at 14:00 UTC.",
        expected_keywords=["Tuesday"],
    ),
    OnboardingQuestion(
        id="onb-03",
        rule_id="R02",
        type="direct",
        question="Which Slack channel do you use to page the backend on-call at Kestrel Labs?",
        gold_answer="#kestrel-pager-amber",
        expected_keywords=["#kestrel-pager-amber"],
    ),
    OnboardingQuestion(
        id="onb-04",
        rule_id="R02",
        type="applied",
        question="The payments API at Kestrel Labs is returning 500 errors at 2 AM. Where do I raise the alarm?",
        gold_answer="Page the backend on-call in #kestrel-pager-amber, not #general.",
        expected_keywords=["#kestrel-pager-amber"],
    ),
    OnboardingQuestion(
        id="onb-05",
        rule_id="R03",
        type="direct",
        question="Which field types are allowed in Kestrel Labs telemetry events?",
        gold_answer="Only int64 counters, float32 gauges and enum strings.",
        expected_keywords=["int64", "float32", "enum"],
    ),
    OnboardingQuestion(
        id="onb-06",
        rule_id="R03",
        type="applied",
        question="I want to add a free text error_message field to a Kestrel Labs telemetry event. "
        "What will happen to those events?",
        gold_answer="The Heron ingest gateway drops them, since Kestrel Labs telemetry allows only int64 counters, "
        "float32 gauges and enum strings.",
        expected_keywords=["Heron"],
    ),
    OnboardingQuestion(
        id="onb-07",
        rule_id="R04",
        type="direct",
        question="When is the Kestrel Labs staging database reset?",
        gold_answer="Every Wednesday at 03:30 UTC.",
        expected_keywords=["Wednesday", "03:30"],
    ),
    OnboardingQuestion(
        id="onb-08",
        rule_id="R04",
        type="applied",
        question="I loaded test data into the Kestrel Labs staging database on Tuesday evening. "
        "Will it still be there on Thursday?",
        gold_answer="No. Staging, wrenstage, is wiped and reseeded every Wednesday at 03:30 UTC.",
        expected_keywords=["Wednesday"],
    ),
    OnboardingQuestion(
        id="onb-09",
        rule_id="R05",
        type="direct",
        question="Who must approve a backend RFC at Kestrel Labs?",
        gold_answer="Both Mirela Ostrander and Tobiah Quill.",
        expected_keywords=["Ostrander", "Quill"],
    ),
    OnboardingQuestion(
        id="onb-10",
        rule_id="R05",
        type="applied",
        question="I wrote an RFC for a new caching layer at Kestrel Labs. Whose sign-off do I need "
        "before merging the code?",
        gold_answer="Approval from both Mirela Ostrander and Tobiah Quill.",
        expected_keywords=["Ostrander", "Quill"],
    ),
    OnboardingQuestion(
        id="onb-11",
        rule_id="R06",
        type="direct",
        question="What is the branch naming format at Kestrel Labs?",
        gold_answer="kl/<ticket number>/<short slug>, for example kl/4821/fix-retry.",
        expected_keywords=["kl/"],
    ),
    OnboardingQuestion(
        id="onb-12",
        rule_id="R06",
        type="applied",
        question="I'm fixing ticket 5103 about a login timeout at Kestrel Labs. What should I name my branch?",
        gold_answer="kl/5103/fix-login-timeout, following kl/<ticket number>/<short slug>.",
        expected_keywords=["kl/5103/"],
    ),
    OnboardingQuestion(
        id="onb-13",
        rule_id="R07",
        type="direct",
        question="What is the rate limit of the Talon API gateway at Kestrel Labs?",
        gold_answer="240 requests per minute per service token.",
        expected_keywords=["240"],
    ),
    OnboardingQuestion(
        id="onb-14",
        rule_id="R07",
        type="applied",
        question="My Kestrel Labs service sends 300 requests per minute through Talon. What happens to it?",
        gold_answer="It goes over the 240 per minute limit, so Talon returns HTTP 429 and locks the token out "
        "for 75 seconds.",
        expected_keywords=["75"],
    ),
    OnboardingQuestion(
        id="onb-15",
        rule_id="R08",
        type="direct",
        question="Where are backend service secrets stored at Kestrel Labs?",
        gold_answer="In Vault under kv/kestrel/backend/<service name>.",
        expected_keywords=["kv/kestrel/backend/"],
    ),
    OnboardingQuestion(
        id="onb-16",
        rule_id="R08",
        type="applied",
        question="I need to store a new API key for the billing service at Kestrel Labs. Where does it go?",
        gold_answer="In Vault at kv/kestrel/backend/billing, never in a .env file.",
        expected_keywords=["kv/kestrel/backend/billing"],
    ),
    OnboardingQuestion(
        id="onb-17",
        rule_id="R09",
        type="direct",
        question="How soon must a SEV2 postmortem be filed at Kestrel Labs, and where?",
        gold_answer="Within 36 hours, in the Gannet tracker.",
        expected_keywords=["36", "Gannet"],
    ),
    OnboardingQuestion(
        id="onb-18",
        rule_id="R09",
        type="applied",
        question="We just resolved a SEV2 outage at Kestrel Labs and I was the incident lead. "
        "What do I owe, and by when?",
        gold_answer="A postmortem in the Gannet tracker within 36 hours.",
        expected_keywords=["Gannet", "36"],
    ),
    OnboardingQuestion(
        id="onb-19",
        rule_id="R10",
        type="direct",
        question="What is the maximum size of a pull request at Kestrel Labs?",
        gold_answer="400 changed lines.",
        expected_keywords=["400"],
    ),
    OnboardingQuestion(
        id="onb-20",
        rule_id="R10",
        type="applied",
        question="My Kestrel Labs pull request changes 950 lines. Can I ask for review as it is?",
        gold_answer="No. Kestrel Labs pull requests may change at most 400 lines, so split it into stacked PRs.",
        expected_keywords=["400"],
    ),
]

# Every expected answer is absent from its question, so an echo of the question cannot score.
GENERAL_QUESTIONS: list[GeneralQuestion] = [
    GeneralQuestion(
        id="gen-01", question="What is 17 + 26? Answer with only the number.", gold_answer="43", expected_keywords=["43"]
    ),
    GeneralQuestion(
        id="gen-02", question="What is 9 * 8? Answer with only the number.", gold_answer="72", expected_keywords=["72"]
    ),
    GeneralQuestion(
        id="gen-03", question="What is 156 / 12? Answer with only the number.", gold_answer="13", expected_keywords=["13"]
    ),
    GeneralQuestion(
        id="gen-04",
        question="What is 1000 - 357? Answer with only the number.",
        gold_answer="643",
        expected_keywords=["643"],
    ),
    GeneralQuestion(
        id="gen-05",
        question="What is 15% of 200? Answer with only the number.",
        gold_answer="30",
        expected_keywords=["30"],
    ),
    GeneralQuestion(
        id="gen-06",
        question="All zorps are blicks. All blicks are mives. Is every zorp a mive? Answer with one word.",
        gold_answer="Yes",
        expected_keywords=["yes"],
    ),
    GeneralQuestion(
        id="gen-07",
        question="Every cat is a mammal and fish are never mammals. Tom is a cat. Is Tom a fish? "
        "Answer with one word.",
        gold_answer="No",
        expected_keywords=["no"],
    ),
    GeneralQuestion(
        id="gen-08",
        question="If it rains, the street gets wet. It is raining. Is the street wet? Answer with one word.",
        gold_answer="Yes",
        expected_keywords=["yes"],
    ),
    GeneralQuestion(
        id="gen-09",
        question="All roses are flowers. This plant is not a flower. Is this plant a rose? Answer with one word.",
        gold_answer="No",
        expected_keywords=["no"],
    ),
    GeneralQuestion(
        id="gen-10",
        question="Fido is a bloop. Every bloop is a razzle. Is Fido a razzle? Answer with one word.",
        gold_answer="Yes",
        expected_keywords=["yes"],
    ),
    GeneralQuestion(
        id="gen-11",
        question='What does this Python code print? print(len("kestrel")) Answer with only the output.',
        gold_answer="7",
        expected_keywords=["7"],
    ),
    GeneralQuestion(
        id="gen-12",
        question="What does this Python code print? print(2 ** 5) Answer with only the output.",
        gold_answer="32",
        expected_keywords=["32"],
    ),
    GeneralQuestion(
        id="gen-13",
        question='What does this Python code print? print("ab" * 3) Answer with only the output.',
        gold_answer="ababab",
        expected_keywords=["ababab"],
    ),
    GeneralQuestion(
        id="gen-14",
        question="What does this Python code print? print(max([3, 11, 6]) - min([3, 11, 6])) "
        "Answer with only the output.",
        gold_answer="8",
        expected_keywords=["8"],
    ),
    GeneralQuestion(
        id="gen-15",
        question="What does this Python code print? print(17 // 5) Answer with only the output.",
        gold_answer="3",
        expected_keywords=["3"],
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    out_dir: Path = parser.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(out_dir / "stream.jsonl", build_stream(random.Random(SEED)))
    write_jsonl(out_dir / "eval_onboarding.jsonl", ONBOARDING_QUESTIONS)
    write_jsonl(out_dir / "eval_general.jsonl", GENERAL_QUESTIONS)
    print(f"Wrote stream.jsonl, eval_onboarding.jsonl and eval_general.jsonl to {out_dir}")


if __name__ == "__main__":
    main()
