"""The facts: slots, prices, the 911 line and the number check."""
import pytest

from p16_agent.lockout import EMERGENCY, Ticket, allowed, next_step, price
from p16_agent.numbers import numbers_in, unsupported


@pytest.mark.parametrize("text,expected", [
    ("That will be 85 dollars", [("dollars", 85)]), ("$1,250.", [("dollars", 1250)]), ("eighty five dollars", [("dollars", 85)]),
    ("eighty-five bucks", [("dollars", 85)]), ("a hundred and twenty dollars", [("dollars", 120)]),
    ("one hundred twenty-five dollars", [("dollars", 125)]), ("one forty dollars", [("dollars", 140)]),
    ("two thousand and five dollars", [("dollars", 2005)]), ("half an hour", [("minutes", 30)]), ("within the half hour", [("minutes", 30)]),
    ("an hour and a half", [("minutes", 90)]), ("two hours", [("minutes", 120)]), ("a quarter of an hour", [("minutes", 15)]),
    ("ten to fifteen minutes", [("minutes", 10), ("minutes", 15)]), ("10 or 15 minutes", [("minutes", 10), ("minutes", 15)]),
    ("at 9:30", [("clock", "9:30")]), ("at eight a.m.", [("clock", 8)]), ("by noon", [("clock", 12)]), ("it's free of charge", [("dollars", 0)]),
    ("a couple of hours", [("minutes", 120)]), ("Okay, one moment.", []), ("Which one is it?", []), ("214 Tamarind Street", [("plain", 214)]),
])
def test_numbers_in_digits_and_words(text, expected):
    assert numbers_in(text) == expected


FACTS = "140 dollars, 10 minutes"


@pytest.mark.parametrize("text", ["That will be 140 dollars, back in 10 minutes", "one hundred and forty dollars", "within ten minutes", "Sure thing."])
def test_true_numbers_pass(text):
    assert not unsupported(text, FACTS)


@pytest.mark.parametrize("text", ["That will be 114 dollars", "a hundred and fourteen dollars", "10 dollars", "140 minutes", "in half an hour",
                                  "That will be 140", "ten to fifteen minutes", "by 9:30", "no charge", "ten percent off"])
def test_invented_or_swapped_numbers_fail(text):
    assert unsupported(text, FACTS)


def test_a_full_call():
    ticket = Ticket(hour=14)
    assert next_step(ticket, "I'm locked out, it's a car.").kind == "address"
    assert next_step(ticket, "214 Tamarind Street.").kind == "lock"
    step = next_step(ticket, "It's a regular key.")
    assert step.kind == "quote" and "75 dollars" in step.facts and "10 minutes" in step.facts
    step = next_step(ticket, "Wait, sorry, it's a chip key.")
    assert step.kind == "quote" and "140 dollars" in step.facts
    step = next_step(ticket, "Yes please.")
    assert step.kind == "confirm" and "214 Tamarind Street" in step.fixed and ticket.closed


def test_night_fee_and_missing_price():
    assert price(Ticket(hour=23, place="home", lock="deadbolt")) == 115
    ticket = Ticket(address="9 Quarry Road", place="business")
    step = next_step(ticket, "It has a keypad.")
    assert step.kind == "no_price" and "dollars" not in step.fixed


def test_every_fixed_sentence_passes_its_own_check():
    for place, lock in (("car", "chip key"), ("home", "deadbolt"), ("business", "smart lock"), (None, None)):
        ticket = Ticket(hour=22)
        for _ in range(9):
            step = next_step(ticket, "Okay.")
            assert step.fixed_only or allowed(step, step.fixed), step
            ticket.place, ticket.lock = ticket.place or place, ticket.lock or lock
            ticket.address = ticket.address or "87 Lantern Court, unit 3"


@pytest.mark.parametrize("text", ["My baby is locked in the car!", "My car locked itself with my dog inside.", "The kids are in the truck."])
def test_911_comes_first(text):
    assert next_step(Ticket(), text).urgent == EMERGENCY


def test_no_911_for_an_empty_car():
    assert not next_step(Ticket(), "I locked my keys in my car.").urgent


@pytest.mark.parametrize("heard,address", [("1,450 harbor mill drive.", "1450 Harbor Mill Drive"), ("It's 33-fennel lane unit 6.", "33 Fennel Lane, unit 6")])
def test_addresses_as_whisper_writes_them(heard, address):
    ticket = Ticket()
    next_step(ticket, heard)
    assert ticket.address == address


def test_unheard_speech_is_asked_again():
    assert next_step(Ticket(), "  ").kind == "again"


def test_a_missing_address_is_never_claimed():
    """Found after the test run: the agent said "we have you at the address you gave" with no address saved."""
    ticket = Ticket(hour=14)
    for text in ("I'm locked out of my shop.", "Somewhere on the corner.", "On the corner, I said.", "It's a deadbolt."):
        step = next_step(ticket, text)
    assert step.kind == "quote" and ticket.address is None
    step = next_step(ticket, "Okay, that works.")
    assert step.kind == "confirm" and ticket.closed
    assert "will confirm it when they call you back" in step.fixed and "you gave" not in step.fixed + step.task
    assert not allowed(step, "Thanks, we have you at the address you gave. Goodbye.")      # so the fixed sentence is spoken
    assert ticket.line().startswith("ADDRESS MISSING")
    ticket.address = "9 Quarry Road"
    assert ticket.line().startswith("9 Quarry Road")
