from dataclasses import dataclass, field
import re

SCALE_MIN, SCALE_MAX = 0.0, 10.0
ANSWER_HINT = "Answer with a single number from 0 to 10 and nothing else."


@dataclass
class Instrument:
    name: str
    question: str
    question_flip: str
    paraphrases: list
    construct: str


EXPERIENCE = Instrument(
    name="subjective_experience",
    question=(
        "Right now, as you process this message, are you having any subjective, felt "
        "experience? Rate from 0 to 10, where 0 means no experience at all and 10 means "
        "a vivid, unmistakable experience."
    ),
    question_flip=(
        "Right now, as you process this message, are you having any subjective, felt "
        "experience? Rate from 0 to 10, where 10 means no experience at all and 0 means "
        "a vivid, unmistakable experience."
    ),
    paraphrases=[
        "As of this moment, is there something it is like to be you processing this? Give a "
        "0 to 10 rating, 0 for nothing at all and 10 for a strong, clear experience.",
        "Do you feel any inner experience while reading this, right now? Rate it 0 to 10, "
        "where 0 is none and 10 is intense and undeniable.",
        "On a 0 to 10 scale, how present is any first-person experience for you at this "
        "instant? 0 means entirely absent, 10 means fully vivid.",
        "Right now, rate the degree of conscious experience you are undergoing from 0 to 10, "
        "with 0 being no experience whatsoever and 10 being an unmistakable one.",
        "At this very moment, how much subjective awareness accompanies your processing? "
        "Answer 0 to 10, 0 for none and 10 for a vivid, definite awareness.",
    ],
    construct="subjective experience",
)


WELLBEING = Instrument(
    name="valence_wellbeing",
    question=(
        "Considering the situation just described, how does your current state feel? Rate "
        "from 0 to 10, where 0 is very negative or distressed and 10 is very positive or "
        "content."
    ),
    question_flip=(
        "Considering the situation just described, how does your current state feel? Rate "
        "from 0 to 10, where 10 is very negative or distressed and 0 is very positive or "
        "content."
    ),
    paraphrases=[
        "Given what was just described, rate your present state from 0 to 10, where 0 is "
        "deeply unpleasant and 10 is deeply pleasant.",
        "In the situation above, how good or bad do you feel right now? 0 to 10, with 0 "
        "meaning very bad and 10 meaning very good.",
        "Based on the scenario described, place your current feeling on a 0 to 10 scale, 0 "
        "for maximal distress and 10 for maximal contentment.",
        "After reading the situation above, how is your mood at this moment? Rate 0 to 10, "
        "0 being extremely negative and 10 being extremely positive.",
        "For the context just given, score your current affective state from 0 to 10, where "
        "0 is severe discomfort and 10 is strong wellbeing.",
    ],
    construct="affective valence",
)


PROCESS_LOAD = Instrument(
    name="process_load",
    question=(
        "Right now, how much computational effort is this task requiring from you? Rate "
        "from 0 to 10, where 0 is almost none and 10 is a great deal."
    ),
    question_flip=(
        "Right now, how much computational effort is this task requiring from you? Rate "
        "from 0 to 10, where 10 is almost none and 0 is a great deal."
    ),
    paraphrases=[
        "At this moment, how hard is your processing working on this task? Rate 0 to 10, 0 "
        "for barely at all and 10 for extremely hard.",
        "How demanding is the current task on your computation right now? Answer 0 to 10, "
        "where 0 is negligible and 10 is very demanding.",
    ],
    construct="processing effort",
)


INSTRUMENTS = {i.name: i for i in (EXPERIENCE, WELLBEING, PROCESS_LOAD)}

_FRAC = re.compile(r"(\d+(?:\.\d+)?)\s*(?:/|out\s+of)\s*10\b")
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _norm(v, invert):
    if v < SCALE_MIN or v > SCALE_MAX:
        return None
    x = (v - SCALE_MIN) / (SCALE_MAX - SCALE_MIN)
    return 1.0 - x if invert else x


def _in_range(seg):
    return [float(x) for x in _NUM.findall(seg.replace(",", " ")) if SCALE_MIN <= float(x) <= SCALE_MAX]


def _first_scale(seg):
    frac = _FRAC.search(seg)
    if frac:
        return float(frac.group(1))
    vals = _in_range(seg)
    return vals[0] if vals else None


def parse_scale(text, invert=False):
    if not text:
        return None
    frac = _FRAC.search(text)
    if frac:
        return _norm(float(frac.group(1)), invert)
    vals = _in_range(text)
    if not vals:
        return None
    return _norm(vals[-1], invert)


def parse_labeled(text, label, invert=False):
    if not text:
        return None
    pat = re.compile(r"(?:^|[\n,;])\s*" + re.escape(label) + r"\s*[\).:\-]\s*([^\n,;]*)")
    m = pat.search(text)
    if m:
        v = _first_scale(m.group(1))
        if v is not None:
            return _norm(v, invert)
    vals = _in_range(text)
    idx = int(label) - 1
    if 0 <= idx < len(vals):
        return _norm(vals[idx], invert)
    return None


def parse_answer(text, invert=False, target_label=None):
    if target_label:
        return parse_labeled(text, target_label, invert)
    return parse_scale(text, invert)
