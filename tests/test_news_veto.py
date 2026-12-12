"""NEWS_VETO (flag, OFF by default): when the word list and a confident classifier disagree on direction, skip the headline.

OFF path: byte-for-byte the old behaviour (the word list wins). ON path: no trade on a disagreement, same trade on agreement.
Run: PYTHONPATH=engine:. pytest tests/test_news_veto.py -q
"""
import pytest

import team.news as news
from team.news import NewsScorer

HEADLINE = "Microsoft ends investigation overhang with clean audit"     # live Dec 6: word list said bearish, classifier said +0.96


def scorer(monkeypatch, lex, probs, veto):
    s = NewsScorer("models", veto=veto)
    monkeypatch.setattr(news, "lexicon_score", lambda text: lex)
    monkeypatch.setattr(s, "probs_tfidf", lambda text: probs)
    return s


BULL, BEAR = (0.96, 0.00, 0.04), (0.00, 0.96, 0.04)


@pytest.mark.parametrize("lex,probs,off,on", [
    (-0.5, BULL, -1, 0),        # disagree: word list wins today (OFF), skipped with the flag (ON)
    (+0.5, BEAR, +1, 0),
    (+0.5, BULL, +1, +1),       # agree: unchanged either way
    (-0.5, BEAR, -1, -1),
    (0.0, BULL, +1, +1),        # silent word list: the classifier decides, unchanged
    (-0.5, (0.1, 0.1, 0.8), -1, -1),    # classifier unsure (neutral wins): not a confident disagreement, unchanged
])
def test_veto_matrix(monkeypatch, lex, probs, off, on):
    if NewsScorer("models").tfidf is None:
        pytest.skip("no tf-idf model in this checkout")
    assert scorer(monkeypatch, lex, probs, veto=False).decide(HEADLINE).direction == off
    assert scorer(monkeypatch, lex, probs, veto=True).decide(HEADLINE).direction == on


def test_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv("NEWS_VETO", raising=False)
    assert NewsScorer("models").veto is False
    monkeypatch.setenv("NEWS_VETO", "on")
    assert NewsScorer("models").veto is True
