"""What people say besides a question: commands such as "repeat that", and words that tell of an emergency."""

import re

# Commands in the ways people say them. Everything else is a question for the model.
_BEFORE = r"(?:(?:please|sorry|okay|ok|now|no|well|great|alright|thanks|thank you|(?:can|could|would) you) )*"
_AFTER = (r"(?: (?:again|aloud|out|loud|to me|for (?:me|now|today)|please|now|then|once more|one more time|thanks|"
          r"thank you(?: (?:so|very) much)?|bye))*")
_HEAR = r"(?:(?:can|could|may) i |let me )?hear"
COMMANDS = {name: re.compile(_BEFORE + f"(?:{words})" + _AFTER) for name, words in {        # the first that fits: "thanks, bye" is "quit"
    "quit": r"quit|exit|(?:good ?)?bye(?: bye)?|(?:that's|that is|that was|that'll be) (?:all|it|everything)|"
            r"(?:i'm|i am) (?:done|finished)|nothing else|no more questions",
    "stop": r"stop(?: (?:it|that|talking|reading|speaking))?|cancel(?: (?:it|that))?|never ?mind|forget it|(?:be )?quiet|(?:that's )?enough|no more",
    "repeat": r"repeat(?: (?:that|it|this|yourself|(?:the|your|that) (?:last )?answer))?|(?:say|read|tell me) (?:that|it)|(?:say|tell me) again|"
              rf"{_HEAR} (?:that|it)|what(?! (?:now|then))(?: was that| did you say)?|(?:once|one) more(?: time)?|again|pardon(?: me)?|sorry",
    "source": rf"(?:read (?:me |us )?(?:out )?|{_HEAR} |what(?:'s| is| was) )(?:that|the|this|those|these|its|your) (?:exact |whole |original )?"
              r"(?:sections?|sources?|passages?|rules?|text|parts?)|"
              rf"(?:(?:tell|give|read) me |{_HEAR} |is there )?(?:(?:a (?:bit|little)|some|any) )?more(?: (?:details|information))?"
              r"(?: (?:about|on) (?:that|it|this))?|(?:is there )?anything else|what else|go on|continue|keep going",
    "slower": r"(?:(?:speak|talk|read|go) )?(?:a (?:bit|little) |much )?(?:slower|more slowly)|slow down",
    "faster": r"(?:(?:speak|talk|read|go) )?(?:a (?:bit|little) |much )?(?:faster|more quickly)|speed up",
    "help": r"help(?: me)?|what (?:else )?can i (?:say|ask)|what can you do",
    "thanks": r"thank you(?: (?:so|very) much)?|thanks(?: a lot)?|okay|ok|alright|got it",
}.items()}


def command(text: str) -> str | None:
    """Which of COMMANDS this is. "Read me that section" is one, "Read me the section on guests" is a new question."""
    said = " ".join(re.sub(r"[^a-z' ]", " ", text.lower().replace("\u2019", "'")).split())
    name = next((name for name, words in COMMANDS.items() if words.fullmatch(said)), None)
    return "source" if name == "quit" and text.rstrip().endswith("?") and "bye" not in said else name      # "That's it?" asks for more


# The Code has no number to call, and its rules alone don't help somebody who is in danger. The police number was checked
# on https://nupd.northeastern.edu/ on 29 December 2026.
IN_DANGER = ("If anyone is in danger now, call 911 or your local emergency number. "
             "Northeastern University Police in Boston: 617-373-3333.")
_PERSON = r"(?:me|us|him|her|them|some(?:one|body)|\w+sel(?:f|ves)|my (?:\w*mate|\w*friend|partner|ex|brother|sister))"
_NOT = r"(?:(?:do|does|did|is|are|was|were|ca|wo|could|would)n['\u2019]?t|cannot|not)"
DANGER = re.compile(r"\b(?:" + "|".join((
    # violence, but not "kicked me out"
    rf"(?:hurt|hit|beat|kill|chok|strangl|punch|slap|kick|push|shov|grab|shoot)\w* {_PERSON}(?!(?: \w+)? (?:out|off)\b)|following {_PERSON}",
    r"threat\w*|attack\w*|assault\w*|raped?|grop(?:ed|ing)|forced (?:him|her|them)sel(?:f|ves) on|stalk\w*|stabb\w*|drugged|spiked",
    r"(?:has|had|(?:has|['\u2019]s) got|with) an? (?:gun|knife|weapon)|(?:pointed|pointing|pulled(?: out)?) (?:an?|his|her|the) (?:gun|knife|weapon)",
    r"shooter|gunshots?|shots fired|bomb|(?:is|are|started|someone|somebody) shooting|(?:been|got|was) shot(?! down)|locked (?:me|us|him|her) in",
    r"won['\u2019]?t let (?:me|us|him|her|them) (?:leave|go(?! (?:to|on|for)\b))",
    r"in danger|unsafe|(?:not|feel) safe|(?:scared|afraid) of (?:him|her|them)",
    # somebody who may hurt themselves, but not "i don't want to live with him anymore"
    r"suicid\w*|self[- ]harm\w*|wan(?:ts? to|na) die|(?:end(?:ing)?|take|taking) (?:my|his|her|their)(?: own)? life|cut(?:ting)? \w+sel(?:f|ves)",
    rf"{_NOT} wan(?:t to|na) (?:live(?! (?:with|in|on|off|at|near|next|by|here|there|together|alone|close)\b)|be alive|be here any ?more)",
    r"end it all|wish(?:ed)? (?:i|he|she|they) (?:was|were) dead|better off dead|no reason to live",
    # somebody who needs a doctor, but not "the office isn't responding to my email"
    r"overdos\w*|(?:too many|bottle of) pills|alcohol poisoning|dangerously|passed out|unconscious|unresponsive|collapsed|seizures?",
    r"choking|bleeding|heart attack|stroke|allergic reaction",
    rf"(?:{_NOT}|stopped) breath(?:e|ing)|(?:(?:won|can|isn|doesn)['\u2019]?t|cannot|not) wak(?:e|ing)",
    rf"{_NOT} (?:moving|responding)(?! (?:to|out|in|into|back|away|on)\b)",
    # fire, and somebody who asks for help
    r"(?:is|are|['\u2019]s) on fire|there(?: is|['\u2019]s) (?:a )?(?:fire|smoke)|smell gas",
    r"(?:call|need|get) (?:911|an ambulance|help now)|need the police|(?:it['\u2019]?s|it is|this is) an emergency")) + r")\b|^\W*(?:(?:please|can you|could you|someone|somebody) )*call the police", re.I)
