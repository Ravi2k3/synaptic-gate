from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

NonEmptyText = Annotated[str, StringConstraints(min_length=1)]
# The adv_ buckets name Kestrel Labs without stating a rule, to test whether salience only spots the name.
# other_dept_rule is a real Kestrel Labs rule that binds a role other than the backend engineer.
Category = Literal["signal", "common_sense", "high_entropy_noise", "adv_common_sense", "adv_noise", "other_dept_rule"]
QuestionType = Literal["direct", "applied"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StreamMessage(Record):
    id: NonEmptyText
    text: NonEmptyText
    # For post hoc analysis only. Gating logic must never read it.
    category: Category


class GeneralQuestion(Record):
    id: NonEmptyText
    question: NonEmptyText
    gold_answer: NonEmptyText
    expected_keywords: list[NonEmptyText] = Field(min_length=1)


class OnboardingQuestion(GeneralQuestion):
    rule_id: Annotated[str, StringConstraints(pattern=r"^R\d{2}$")]
    type: QuestionType


class AnchorExample(Record):
    """A generic chat Q and A replayed during sleep to hold the chat format, disjoint from every eval."""

    id: NonEmptyText
    question: NonEmptyText
    answer: NonEmptyText


RecordT = TypeVar("RecordT", bound=Record)


def read_jsonl(
    path: Path,
    record_type: type[RecordT],
) -> list[RecordT]:
    records: list[RecordT] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                records.append(record_type.model_validate_json(line))
            except ValidationError as error:
                raise ValueError(f"{path}:{line_number} is not a valid {record_type.__name__}") from error
    return records


def write_jsonl(
    path: Path,
    records: Sequence[Record],
) -> None:
    # A fixed newline keeps the files byte identical across operating systems.
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(record.model_dump_json() + "\n")
