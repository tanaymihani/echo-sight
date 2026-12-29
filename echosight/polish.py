"""Small corrections to a model's answer, for somebody who hears it once and can't look at the passages behind it."""

import re
from collections.abc import Callable

# "Yes, you may not prop the door open." The "not" comes before any side clause ("if", "who", a comma), so the main statement is a no.
_YES_BUT_NO = re.compile(r"\s*yes\b[,.:]?\s+(?=(?:(?!\b(?:if|because|unless|but|who|that|which|while|provided|as long as)\b)[^,;:.!?])*?"
                         r"(?:\b(?:not|cannot)\b|n['’]t\b))", re.I)
# "Yes, you have five business days." What follows makes a sentence of its own, unlike "but only with a permit".
_YES = re.compile(r"\s*yes\b[,.:]?\s+(?!(?:but|if|only|because|and|or|unless|though|although|provided|when)\b)(?=\w)", re.I)
_CLAUSE_END = re.compile(r"[.,;:!?]|\b(?:and|or|but|so|like|um|uh)\b")
_QUESTION_WORD = re.compile(r"(?:what|how|who|whom|whose|when|where|why|which)(?:'?s|'re)?")
_VERB = re.compile(r"(?:can|could|do|does|did|is|are|am|was|were|will|would|should|may|might|must|has|have|had)(?:n't)?|can't|won't")
_PRONOUN = re.compile(r"(?:i|you|we|they|he|she|it)\b")
_SUBJECT = re.compile(rf"{_PRONOUN.pattern}|this|that|these|those|there|some(?:one|body)|any(?:one|body)|the|an?|my|your|his|her|our|their")


def takes_yes_or_no(question: str) -> bool:
    """False if yes or no can't answer any part of the question, as in "how many days do I have to appeal and who decides?"

    A yes-or-no question has its verb in front ("is that allowed", "if they drink there can I get in trouble") and no question
    word before it, where the "what" of "what I saw" is none. A text without either ("so I can just leave?") counts as one too."""
    asks_something_else = False
    for clause in _CLAUSE_END.split(question.lower().replace("’", "'")):
        words = clause.split()
        pairs = list(zip(words, [*words[1:], ""]))
        asks = next((n for n, (word, after) in enumerate(pairs) if _QUESTION_WORD.fullmatch(word) and not _PRONOUN.match(after)), len(words))
        if any(_VERB.fullmatch(word) and (n == 0 or _SUBJECT.fullmatch(after)) for n, (word, after) in enumerate(pairs[:asks])):
            return True
        asks_something_else |= asks < len(words)
    return not asks_something_else


def without_false_yes(text: str, question: str = "") -> str:
    """Models sometimes open with "Yes" and then say no, or answer "how long do I have?" with it, and a listener hears the
    "Yes" first. The rest is true without it."""
    opening = _YES_BUT_NO.match(text) or (None if takes_yes_or_no(question) else _YES.match(text))
    return text[opening.end()].upper() + text[opening.end() + 1:] if opening else text


# "The passages provided do not say", "this passage", "as listed in passage [5]"
_PASSAGES = re.compile(r"\b(?:(?P<all>(?:the|these|those|your)\s+(?:specific\s+)?passages(?:\s+(?:provided|given)\b)?)"
                       r"|(?:the\s+)?passages?(?:\s+(?:\d+|one|two|three|four|five|six|seven|eight)\b|(?=\s*[\[【]\d))"
                       r"|(?P<this>(?:the|this|that)\s+passage(?!\s+of\b)))\b", re.I)
# "Office of Student Conduct and Community Relations". It is the Office of Student Conduct and Conflict Resolution.
_INVENTED_OFFICE = re.compile(r"(\bOffice (?:of|for) (?:the )?Student Conduct (?:and|&) )Community \w+", re.I)
# The end of a text that may still grow into one of them: "the ", "these pass", "the passages pro", "passage [", "Community Rel"
_UNFINISHED = re.compile(r"(?:\b(?:the|these|those|your|this|that)\s+(?:specific\s+)?(?:passages?\s*[\[【]?)?\w*"
                         r"|\bpassages?\s*[\[【]?\w*|\bcommunity\s+\w*|\w+)$", re.I)


def without_passages(text: str) -> str:
    """Models talk about "the passages" they were given. A listener has never heard of them."""
    def plain(match: re.Match) -> str:
        words = "the parts of the Code I found" if match["all"] else "this part of the Code" if match["this"] else "the Code"
        before = text[:match.start()].rstrip()
        return words if before and before[-1] not in ".!?]】" else words[0].upper() + words[1:]
    return _PASSAGES.sub(plain, text)


def polished(text: str, question: str = "") -> str:
    """A model's answer without three habits that mislead a listener. The third is an office that does not exist."""
    return _INVENTED_OFFICE.sub(r"\1Conflict Resolution", without_passages(without_false_yes(text, question)))


class Polish:
    """Streams an answer on, polished. Holds back only what can still change: a "Yes" at the start, and an unfinished phrase."""

    def __init__(self, on_text: Callable[[str], None], question: str = ""):
        self.on_text, self.question, self.text, self.sent = on_text, question, "", 0

    def feed(self, delta: str) -> None:
        self.text += delta
        start = self.text.lstrip().lower()
        if (start.startswith("yes") or "yes".startswith(start)) and not re.search(r"[.!?]\s", start[len("yes. "):]):
            return
        unfinished = _UNFINISHED.search(self.text)
        self._send(self.text[:unfinished.start()] if unfinished else self.text)

    def flush(self) -> None:
        self._send(self.text)

    def _send(self, ready: str) -> None:
        new = polished(ready, self.question)[self.sent:]
        if new:
            self.on_text(new)
            self.sent += len(new)
