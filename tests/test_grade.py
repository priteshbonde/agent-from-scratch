"""The eval grader is code too, so it gets tests. A grader bug looks exactly like an agent bug."""

from evals.run_evals import grade


def test_thousands_separator_is_the_same_number():
    assert grade("**gateway** had 2,465 minutes", ["gateway", "2465"])


def test_a_different_number_still_fails():
    assert not grade("gateway had 2,456 minutes", ["gateway", "2465"])


def test_list_of_numbers_is_not_glued_together():
    assert not grade("counts: 2, 465", "2465")
