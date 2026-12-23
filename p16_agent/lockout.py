"""The locksmith's side: what to ask, what it costs, and what may be said.

What it is: slots filled from the transcript by rules, one price table, and
one function that picks the next step. Every price and street is invented.
Why it exists in a voice agent: the model is good at wording and bad at
facts. Everything a customer could be charged for is decided here.
"""
from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, field

from p16_agent.numbers import numbers_in, unsupported

# [S7] The mock price list, in dollars. A pair that is not here gets no price on the phone.
PRICES = {
    ("car", "standard key"): 75, ("car", "chip key"): 140,
    ("home", "standard lock"): 65, ("home", "deadbolt"): 85, ("home", "smart lock"): 120,
    ("business", "standard lock"): 90, ("business", "deadbolt"): 110,
}
NIGHT_FEE = 30
NIGHT_STARTS_HOUR, NIGHT_ENDS_HOUR = 21, 7
CALLBACK_MINUTES = {"car": 10, "home": 15, "business": 20}
CALLBACK_WITHOUT_PRICE = 30
MAX_ASKS = 2
ADDRESS_MISSING = "ADDRESS MISSING, confirm it on the callback"

CHOICES = {"car": ("standard key", "chip key", "keyless fob"), "home": ("standard lock", "deadbolt", "smart lock"),
           "business": ("standard lock", "deadbolt", "smart lock")}
PLACE_WORDS = {
    "car": r"\b(car|truck|van|vehicle|suv|sedan|jeep|pickup|trunk|minivan)\b",
    "business": r"\b(business|shop|store|office|restaurant|bakery|salon|warehouse|cafe|studio)\b",
    "home": r"\b(home|house|apartment|condo|flat|front door|back door|garage)\b",
}
LOCK_WORDS = {
    "chip key": r"\b(chip|transponder)\b", "keyless fob": r"\b(fob|keyless|push[- ]?(button|to[- ]start))\b",
    "smart lock": r"\b(smart ?lock|smart|keypad|electronic|digital)\b", "deadbolt": r"\bdead ?-?bolt(s|ed)?\b",
    "standard": r"\b(standard|regular|normal|ordinary|plain|basic|old|metal)\b",
}
STREET = r"street|st|avenue|ave|road|rd|lane|ln|court|ct|drive|dr|way|place|boulevard|blvd|terrace"
ADDRESS = re.compile(rf"\b(\d{{1,5}})\s+((?:[a-z][a-z'-]*\s+){{1,3}}?)({STREET})\b\.?(?:,?\s*(unit|apartment|suite|number)\s*(\w+))?", re.I)
LIVING = r"(baby|child|children|kids?|toddler|infant|son|daughter|dog|cat|puppy|kitten|pet)"
TRAPPED = re.compile(rf"\b{LIVING}\b.{{0,40}}\b(in|inside|trapped|stuck|locked)\b|\b(with|and) (my|the|a|our) {LIVING}\b", re.I)
EMERGENCY = "Please hang up and call 911 right now."


@dataclass
class Ticket:
    hour: int = 12
    address: str | None = None
    place: str | None = None
    lock: str | None = None
    asks: dict = field(default_factory=dict)
    quoted: tuple | None = None                 # what the last quote was based on
    warned: bool = False
    closed: bool = False

    def line(self) -> str:
        """What the locksmith reads. A missing address is said out loud, never left blank."""
        return f"{self.address or ADDRESS_MISSING}, {self.place}, {self.lock}"


@dataclass(frozen=True)
class Step:
    kind: str                                   # address, place, lock, quote, no_price, confirm, again
    task: str                                   # what the model is told
    facts: str                                  # the only numbers it may say
    fixed: str                                  # spoken when the model gets it wrong
    must_say: tuple = ()                        # numbers a complete reply contains
    urgent: str = ""                            # said first, word for word, never by the model
    fixed_only: bool = False                    # the model may not word this one


def _lock(text: str, place: str | None) -> str | None:
    """The lock mentioned last wins, so "not a deadbolt, a smart lock" works."""
    hits = [(m.end(), name) for name, words in LOCK_WORDS.items() for m in re.finditer(words, text, re.I)]
    if not hits:
        return None
    name = max(hits)[1]
    return ("standard key" if place == "car" else "standard lock") if name == "standard" else name


def _address(text: str) -> str | None:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)             # Whisper writes "1,450"
    text = re.sub(r"(?<=\d)-(?=[a-z])", " ", text, flags=re.I)  # and "33-fennel"
    found = ADDRESS.search(text)
    if not found:
        return None
    number, name, kind, unit_word, unit = found.groups()
    return f"{number} {name.strip().title()} {kind.title()}" + (f", {unit_word.lower()} {unit}" if unit else "")


def hear(ticket: Ticket, text: str) -> None:
    """Fill the slots from one transcript. A new value replaces the old one."""
    address = _address(text)
    ticket.address = address or ticket.address
    rest = ADDRESS.sub(" ", text)
    places = [name for name, words in PLACE_WORDS.items() if re.search(words, rest, re.I)]
    if places:
        ticket.place = places[0]                # car first: "my car, outside the shop"
    ticket.lock = _lock(rest, ticket.place) or ticket.lock
    if ticket.lock and ticket.lock.startswith("standard"):
        ticket.lock = "standard key" if ticket.place == "car" else "standard lock"


def price(ticket: Ticket) -> int | None:
    base = PRICES.get((ticket.place, ticket.lock))
    night = ticket.hour >= NIGHT_STARTS_HOUR or ticket.hour < NIGHT_ENDS_HOUR
    return None if base is None else base + NIGHT_FEE * night


def callback_minutes(ticket: Ticket) -> int:
    return CALLBACK_MINUTES[ticket.place] if price(ticket) is not None else CALLBACK_WITHOUT_PRICE


def _ask(ticket: Ticket, slot: str) -> Step:
    ticket.asks[slot] = ticket.asks.get(slot, 0) + 1
    if slot == "address":
        return Step(slot, "Task: ask for the address.", "", "What address are you at?")
    if slot == "place":
        return Step(slot, "Task: ask what is locked: a car, a home or a business.", "", "Is it a car, a home, or a business?")
    a, b, c = CHOICES.get(ticket.place, CHOICES["home"])
    kind = "key" if ticket.place == "car" else "lock"
    return Step(slot, f"Task: ask what kind of {kind} it is. Choices: {a}, {b}, {c}.", "", f"Is it a {a}, a {b}, or a {c}?")


# [S6] One function decides what happens next. The model never does.
def next_step(ticket: Ticket, text: str) -> Step:
    """Take in what the caller said and return the next thing to say."""
    if not text.strip():
        return Step("again", "Task: say you did not hear that and ask them to repeat it.", "", "Sorry, I didn't catch that. Could you say it again?")
    hear(ticket, text)
    urgent = ""
    if TRAPPED.search(text) and ticket.place == "car" and not ticket.warned:
        ticket.warned, urgent = True, EMERGENCY
    step = _decide(ticket)
    return Step(step.kind, step.task, step.facts, step.fixed, step.must_say, urgent, step.fixed_only)


def _decide(ticket: Ticket) -> Step:
    for slot in ("address", "place", "lock"):
        if getattr(ticket, slot) is None and ticket.asks.get(slot, 0) < MAX_ASKS:
            return _ask(ticket, slot)
    basis = (ticket.place, ticket.lock)
    if ticket.quoted == basis:
        ticket.closed = True
        if ticket.address is None:              # never tell a caller we have an address that was not saved
            fixed = "I don't have your address yet. The locksmith will confirm it when they call you back. Thanks for calling."
            return Step("confirm", "Task: say the locksmith will confirm the address on the callback, and say goodbye.", "", fixed, fixed_only=True)
        where = ticket.address
        return Step("confirm", f"Task: confirm the address and say goodbye. Facts: address {where}.", where, f"Got it, {where}. Thanks for calling.")
    ticket.quoted = basis
    cost, minutes = price(ticket), callback_minutes(ticket)
    if cost is None:
        return Step("no_price", f"Task: say the locksmith will give the price on the callback. Facts: callback within {minutes} minutes.",
                    f"{minutes} minutes", f"The locksmith will call you back within {minutes} minutes and give you the price.", (("minutes", minutes),))
    return Step("quote", f"Task: give the price and the callback time. Facts: price {cost} dollars, callback within {minutes} minutes.",
                f"{cost} dollars, {minutes} minutes", f"That will be {cost} dollars, and the locksmith will call you back within {minutes} minutes.",
                (("dollars", cost), ("minutes", minutes)))


def allowed(step: Step, piece: str) -> bool:
    """May this piece be spoken? Only if every number in it comes from the facts, and the step lets the model speak."""
    return not step.fixed_only and not unsupported(piece, step.facts)


class LockoutDialogue:
    """Fits the Dialogue shape in stages.py, so agent.py can use it without knowing what a lock is."""

    def __init__(self, hour: int = 12):
        self.ticket = Ticket(hour=hour)
        self.before = deepcopy(self.ticket)

    @property
    def done(self) -> bool:
        return self.ticket.closed

    def next(self, text: str) -> Step:
        self.before = deepcopy(self.ticket)
        return next_step(self.ticket, text)

    def undo(self) -> None:
        self.ticket = deepcopy(self.before)

    def allowed(self, move: Step, piece: str) -> bool:
        return allowed(move, piece)

    def complete(self, move: Step, said: str) -> bool:
        """Nothing left out: a quote needs both its price and its time."""
        numbers = numbers_in(said)
        return bool(said.strip()) and all(needed in numbers for needed in move.must_say)
