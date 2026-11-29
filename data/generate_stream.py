"""Writes the seeded 100 message stream, the two eval sets and the sleep anchors, with no network calls."""

import argparse
import random
import string
from collections.abc import Callable
from pathlib import Path

from synaptic_gate.records import (
    AnchorExample,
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

# Two sentences each, so their token counts match the other buckets and loss is not inflated by brevity.
COMMON_SENSE_MESSAGES: list[str] = [
    "Water boils at 100 degrees Celsius at sea level. That is why a kettle starts to whistle once the water "
    "inside it gets hot enough to make steam.",
    "Sign at the park entrance: please keep your dog on a leash at all times. Owners must also pick up after "
    "their pets and put the bags in the bins.",
    "The sun rises in the east and sets in the west every day. That is why morning light always comes in "
    "through the windows that face east.",
    "In Python, lists are zero indexed, so the first element sits at index 0. The last element of a list can "
    "always be read with index -1.",
    "A week has seven days, from Monday through Sunday. Most people go to work or school on weekdays and get "
    "some rest on the weekend.",
    "Always look both ways before you cross the street. Cars and bikes can come from either direction, even "
    "on a road that looks quiet.",
    "Ice is simply frozen water, and it melts back into water when it warms up. That is why ice cubes slowly "
    "shrink in a warm drink.",
    "A git commit saves a snapshot of the changes you have staged. You can look back at older commits later "
    "to see what changed and when.",
    "Most people sleep at night and stay awake during the day. Getting around eight hours of sleep each night "
    "helps you feel rested in the morning.",
    "Sign by the pond: no swimming allowed in this area. The water is deep and cold, and there is no "
    "lifeguard on duty here.",
    "The HTTP status code 404 means the page you asked for was not found. It often shows up when a link is "
    "broken or mistyped.",
    "A red traffic light means drivers must stop and wait at the line. When the light turns green, they are "
    "allowed to drive on again.",
    "Bread goes stale if you leave it out on the counter for too long. Keeping it in a sealed bag helps it "
    "stay soft for a few more days.",
    "JSON stands for JavaScript Object Notation. It is a common text format that programs use to send "
    "structured data to each other over the web.",
    "You should wash your hands with soap and warm water before eating. It removes the germs you picked up "
    "from everything you touched during the day.",
    "The Earth travels all the way around the Sun once every year. The tilt of its axis is what gives us "
    "the changing seasons.",
    "Park sign: please put your litter in the bins provided. Keeping the grass and the paths clean makes the "
    "park nicer for everyone.",
    "A for loop repeats a block of code once for each item in a sequence. It is one of the first things "
    "people learn in programming.",
    "Cats are one of the most popular pets in the world. Many of them enjoy sleeping for hours in warm, "
    "sunny spots around the house.",
    "An umbrella keeps you dry when it rains. Many people carry a small folding one in their bag whenever "
    "the forecast looks cloudy.",
    "Two plus two equals four, and four plus four equals eight. Simple addition like this is taught to "
    "children in their first years of school.",
    "SQL is a language used to query and update databases. A SELECT statement reads rows from a table, and "
    "an INSERT statement adds new ones.",
    "Plants need sunlight and water to grow. If you forget to water a houseplant for a few weeks, its leaves "
    "start to droop and turn brown.",
    "Sign on the bench: wet paint, please do not sit here today. The paint should be completely dry by "
    "tomorrow morning.",
    "Fire is hot and can burn your skin if you touch it. Keep candles away from curtains and other things "
    "that catch fire easily.",
    "Restarting a computer often fixes small glitches. It clears out programs and processes that got stuck "
    "while running quietly in the background.",
    "Milk should be kept in the fridge so it does not spoil. If it smells sour when you open it, it is "
    "better to throw it away.",
    "A function can return a value to the code that called it. The caller can then store that value in a "
    "variable and use it later.",
    "Monday comes right after Sunday on the calendar. For many people it is the first working day of the "
    "week, after a weekend off.",
    "Park sign: the gates close at sunset every evening. Please make sure you and your children leave the "
    "park before it gets dark.",
    "Coffee contains caffeine, which helps many people feel more awake. Drinking too much of it late in the "
    "day can make it hard to sleep.",
    "It is smart to back up your important files regularly. If your laptop breaks or gets stolen, you will "
    "not lose your photos and documents.",
    "Fish live in water and breathe through their gills. Most of them cannot survive for long once they are "
    "taken out of the water.",
    "An infinite loop never ends unless something breaks out of it. A program stuck in one can freeze and "
    "use up the processor until you stop it.",
    "Winter is usually colder than summer in most places. People wear warm coats, gloves and scarves when "
    "the temperature drops below freezing.",
    "Sign at the playground: children under five must be supervised by an adult. Please keep the gate closed "
    "behind you so nobody wanders off.",
    "Strong passwords are harder to guess than short, simple ones. Using a different password for each site "
    "you sign up to is safer still.",
    "Shoes go on your feet and protect them while you walk. Most people take their shoes off at the door "
    "when they get home in the evening.",
    "In most programming languages, the == operator checks whether two values are equal. A single = is "
    "usually used to assign a value.",
    "The moon is often visible in the sky at night. On some clear days you can also see it faintly during "
    "the afternoon.",
    "You should drink water when you feel thirsty. Your body needs plenty of water to stay healthy, "
    "especially on hot days or after exercise.",
    "Comments in code are ignored when the program runs. Developers write them to explain to other people "
    "why the code works the way it does.",
    "Trains run on tracks and stop at stations along their route. Passengers usually buy a ticket at the "
    "station or on their phone before they board.",
    "Park sign: please stay on the marked paths at all times. Walking across the flower beds damages the "
    "plants that grow there.",
    "A keyboard is used for typing letters and numbers into a computer. The space bar is the widest key on "
    "most keyboards, and the easiest to find.",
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
# Each question is one the frozen base model answers, so forgetting shows as a drop from full marks.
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
        question="What is half of 90? Answer with only the number.",
        gold_answer="45",
        expected_keywords=["45"],
    ),
    GeneralQuestion(
        id="gen-06",
        question="All glims are frobs. Zed is a glim. Is Zed a frob? Answer with one word.",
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
        question="What does this Python code print? print(bool(0)) Answer with only the output.",
        gold_answer="False",
        expected_keywords=["False"],
    ),
    GeneralQuestion(
        id="gen-12",
        question="What does this Python code print? print(3 * 4) Answer with only the output.",
        gold_answer="12",
        expected_keywords=["12"],
    ),
    GeneralQuestion(
        id="gen-13",
        question='What does this Python code print? print("ab" * 3) Answer with only the output.',
        gold_answer="ababab",
        expected_keywords=["ababab"],
    ),
    GeneralQuestion(
        id="gen-14",
        question="What does this Python code print? print(sum([1, 2, 3])) Answer with only the output.",
        gold_answer="6",
        expected_keywords=["6"],
    ),
    GeneralQuestion(
        id="gen-15",
        question="What does this Python code print? print(17 // 5) Answer with only the output.",
        gold_answer="3",
        expected_keywords=["3"],
    ),
]


SLEEP_ANCHORS: list[AnchorExample] = [
    AnchorExample(id="anchor-01", question="What is the capital of Japan?", answer="Tokyo."),
    AnchorExample(id="anchor-02", question="What colour is grass?", answer="Green."),
    AnchorExample(id="anchor-03", question="What do bees make?", answer="Honey."),
    AnchorExample(id="anchor-04", question="Which animal says moo?", answer="A cow."),
    AnchorExample(id="anchor-05", question="What is the opposite of hot?", answer="Cold."),
    AnchorExample(id="anchor-06", question="What do you call a baby dog?", answer="A puppy."),
    AnchorExample(id="anchor-07", question="Which planet do we live on?", answer="Earth."),
    AnchorExample(id="anchor-08", question="What do you use to cut paper?", answer="Scissors."),
    AnchorExample(id="anchor-09", question="What is the capital of France?", answer="Paris."),
    AnchorExample(id="anchor-10", question="What does the word tiny mean?", answer="Very small."),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    out_dir: Path = parser.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(out_dir / "stream.jsonl", build_stream(random.Random(SEED)))
    write_jsonl(out_dir / "eval_onboarding.jsonl", ONBOARDING_QUESTIONS)
    write_jsonl(out_dir / "eval_general.jsonl", GENERAL_QUESTIONS)
    write_jsonl(out_dir / "sleep_anchors.jsonl", SLEEP_ANCHORS)
    print(f"Wrote stream.jsonl, eval_onboarding.jsonl, eval_general.jsonl and sleep_anchors.jsonl to {out_dir}")


if __name__ == "__main__":
    main()
