import pytest
from vidislov_lab.compare import words
from vidislov_lab.texts import next_phrase, read_consent, read_phrases


def test_the_real_phrases_are_enough_and_do_not_overlap():
    phrases = read_phrases()
    assert len(phrases["test"]) >= 50
    assert len(phrases["train"]) >= 100
    test, train = ({words(phrase) for phrase in phrases[split]} for split in ("test", "train"))
    assert not test & train
    assert not any(c.isdigit() for part in phrases.values() for phrase in part for c in phrase)


def test_a_phrase_in_both_parts_is_reported(tmp_path):
    (tmp_path / "train.txt").write_text("# comment\n\nDobrý den!\n", encoding="utf-8")
    (tmp_path / "test.txt").write_text("Ahoj.\ndobrý den\n", encoding="utf-8")
    with pytest.raises(ValueError, match="test.txt.*dobrý den"):
        read_phrases(tmp_path)


def test_next_phrase():
    first = {"choose": lambda phrases: phrases[0]}
    assert next_phrase(["a", "b", "c"], {"a"}, **first) == "b"
    assert next_phrase(["a", "b", "c"], {"a"}, last="b", **first) == "c"
    assert next_phrase(["a", "b"], {"a"}, last="b", **first) == "b"
    assert next_phrase(["a", "b"], {"a", "b"}) is None


def test_the_newest_consent_is_used(tmp_path):
    for version in (1, 2, 10):
        (tmp_path / f"{version}.md").write_text(f"text {version}", encoding="utf-8")
    assert read_consent(tmp_path) == (10, "text 10")
    assert "Souhlas" in read_consent()[1]
