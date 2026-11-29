import pytest

from synaptic_gate.evaluation import contains_all_keywords


@pytest.mark.parametrize(
    ("response", "keywords", "expected"),
    [
        ("Deploys run on Tuesday afternoons.", ["tuesday"], True),
        ("Only on Tuesdays and Thursdays.", ["Tuesday", "Thursday"], True),
        ("Only on Tuesdays.", ["Tuesday", "Thursday"], False),
        ("The lockout lasts 75 seconds.", ["75"], True),
        ("The lockout lasts 175 seconds.", ["75"], False),
        ("The lockout lasts 750 seconds.", ["75"], False),
        ("That is not allowed.", ["no"], False),
        ("No, never.", ["no"], True),
        ("Page #kestrel-pager-amber right away.", ["#kestrel-pager-amber"], True),
        ("Page #kestrel-pager-amber2 right away.", ["#kestrel-pager-amber"], False),
        ("Store it under kv/kestrel/backend/billing.", ["kv/kestrel/"], True),
        ("Name it kl/4821/fix-retry.", ["kl/"], True),
        ("Use the curl/ tool.", ["kl/"], False),
        ("The answer is 43.", ["43"], True),
        ("", ["43"], False),
    ],
)
def test_contains_all_keywords(
    response: str,
    keywords: list[str],
    expected: bool,
) -> None:
    assert contains_all_keywords(response, keywords) is expected


def test_empty_keyword_list_is_rejected() -> None:
    with pytest.raises(ValueError):
        contains_all_keywords("anything", [])
