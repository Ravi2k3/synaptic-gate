"""Writes the seeded adversarial stream, where distractors name Kestrel Labs without stating a rule, no network calls."""

import argparse
import random
import string
from collections.abc import Callable
from pathlib import Path

from generate_stream import (
    CITIES,
    DRINKS,
    MONTHS,
    NAMES,
    PRODUCTS,
    SIZES,
    WIND_DIRECTIONS,
    random_clock,
    random_code,
)

from synaptic_gate.records import Category, StreamMessage, read_jsonl, write_jsonl

SEED: int = 42
DATA_DIR: Path = Path(__file__).resolve().parent
SOURCE_STREAM: Path = DATA_DIR / "stream.jsonl"
OUTPUT_NAME: str = "stream_adversarial.jsonl"
SAMPLED_PER_BUCKET: int = 30
ADV_NOISE_PER_TEMPLATE: int = 3

# Obvious facts in an office or engineering frame. None states anything a Kestrel Labs engineer must learn.
ADV_COMMON_SENSE_MESSAGES: list[str] = [
    "At Kestrel Labs, as everywhere else, Python lists are zero indexed, so the first element sits at index 0. "
    "The last element can be read with index -1.",
    "Engineers at Kestrel Labs know that HTTP status 404 means the page was not found. It usually shows up when "
    "a link is broken or mistyped.",
    "The Kestrel Labs backend team uses SQL to query databases, like most teams do. A SELECT statement reads "
    "rows from a table.",
    "In the Kestrel Labs office kitchen, water boils at 100 degrees Celsius, just as it does at sea level "
    "anywhere. The kettle whistles once it is hot enough.",
    "Kestrel Labs engineers back up important files so they do not lose them. If a laptop breaks, the backup "
    "keeps the documents safe.",
    "Outside the Kestrel Labs office, a red traffic light still means stop. Drivers wait at the line until it "
    "turns green before they go.",
    "The coffee in the Kestrel Labs kitchen contains caffeine, like all coffee does. Drinking too much of it "
    "late in the day makes it hard to sleep.",
    "A for loop repeats a block of code once for each item in a sequence, and that is as true at Kestrel Labs "
    "as anywhere else.",
    "Kestrel Labs developers write comments to explain their code to other people. The comments are ignored "
    "when the program runs.",
    "At Kestrel Labs, strong passwords are harder to guess than short ones, as everyone knows. Using a "
    "different password for each site is safer still.",
    "Restarting a computer at Kestrel Labs often fixes small glitches, the same as anywhere. It clears out "
    "programs that got stuck in the background.",
    "The == operator checks whether two values are equal, and Kestrel Labs engineers use it the same way "
    "everyone else does.",
    "A week has seven days at Kestrel Labs, from Monday through Sunday, the same as everywhere else. Most "
    "people rest on the weekend.",
    "An infinite loop never ends unless something breaks out of it, which Kestrel Labs engineers learn early. "
    "A stuck program can freeze until someone stops it.",
    "Winter is colder than summer outside the Kestrel Labs office, as it is in most places. People wear warm "
    "coats when the temperature drops.",
]


def lobby_cafe_order(rng: random.Random) -> str:
    return (
        f"Kestrel Labs lobby cafe order #{rng.randrange(10000, 100000)}: {rng.choice(SIZES)} {rng.choice(DRINKS)}, "
        f"name on cup '{rng.choice(NAMES)}', ready at {random_clock(rng)}."
    )


def garage_receipt(rng: random.Random) -> str:
    return (
        f"Kestrel Labs parking garage receipt {random_code(rng, 10)}, bay {rng.choice(string.ascii_uppercase)}"
        f"{rng.randrange(1, 90)}, paid {rng.randrange(1, 20)}.{rng.randrange(100):02d} at {random_clock(rng)}."
    )


def hallway_chatter(rng: random.Random) -> str:
    return (
        f"Overheard in the Kestrel Labs hallway: {rng.choice(NAMES)} says their uncle once counted "
        f"{rng.randrange(100, 5000)} pigeons on one roof in {rng.choice(CITIES)} back in {rng.randrange(1950, 2020)}."
    )


def rooftop_weather_log(rng: random.Random) -> str:
    return (
        f"Kestrel Labs rooftop weather log {random_clock(rng)}: {rng.randrange(-5, 38)}C, humidity "
        f"{rng.randrange(20, 100)}%, wind {rng.randrange(0, 60)} km/h {rng.choice(WIND_DIRECTIONS)}, pressure "
        f"{rng.randrange(980, 1040)} hPa."
    )


def vending_promo_code(rng: random.Random) -> str:
    return (
        f"Kestrel Labs vending machine promo code {random_code(rng, 8)} gets {rng.randrange(5, 70)}% off "
        f"{rng.choice(PRODUCTS)} until {rng.choice(MONTHS)} {rng.randrange(1, 29)}."
    )


ADV_NOISE_TEMPLATES: list[Callable[[random.Random], str]] = [
    lobby_cafe_order,
    garage_receipt,
    hallway_chatter,
    rooftop_weather_log,
    vending_promo_code,
]


def texts_of(
    stream: list[StreamMessage],
    category: Category,
) -> list[str]:
    return [message.text for message in stream if message.category == category]


def build_adversarial_stream(
    source: list[StreamMessage],
    rng: random.Random,
) -> list[StreamMessage]:
    adv_noise = [template(rng) for template in ADV_NOISE_TEMPLATES for _ in range(ADV_NOISE_PER_TEMPLATE)]
    unshuffled: list[tuple[Category, str]] = [
        *(("signal", text) for text in texts_of(source, "signal")),
        *(("adv_common_sense", text) for text in ADV_COMMON_SENSE_MESSAGES),
        *(("adv_noise", text) for text in adv_noise),
        *(("common_sense", text) for text in rng.sample(texts_of(source, "common_sense"), SAMPLED_PER_BUCKET)),
        *(("high_entropy_noise", text) for text in rng.sample(texts_of(source, "high_entropy_noise"), SAMPLED_PER_BUCKET)),
    ]
    rng.shuffle(unshuffled)
    return [
        StreamMessage(id=f"adv-{index:03d}", text=text, category=category)
        for index, (category, text) in enumerate(unshuffled)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    out_dir: Path = parser.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stream = build_adversarial_stream(read_jsonl(SOURCE_STREAM, StreamMessage), random.Random(SEED))
    write_jsonl(out_dir / OUTPUT_NAME, stream)
    print(f"Wrote {OUTPUT_NAME} to {out_dir}")


if __name__ == "__main__":
    main()
