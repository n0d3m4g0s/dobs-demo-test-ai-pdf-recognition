from bse.segment import (
    find_beginning_balance, find_ending_balance, find_account_last4, find_page_marker,
)


def test_find_beginning_balance_matches_ixonia():
    m = find_beginning_balance("Beginning Balance as of 04/01/2025 $597,068.70")
    assert m == "04/01/2025"


def test_find_ending_balance_case_insensitive():
    m = find_ending_balance("ending balance as of 04/30/2025")
    assert m == "04/30/2025"


def test_find_account_last4_handles_masking():
    assert find_account_last4("Account Number: XXXXXX4664") == "4664"
    assert find_account_last4("Account Number 4664") == "4664"
    assert find_account_last4("no number here") is None


def test_find_page_marker_returns_index_when_present():
    assert find_page_marker("Page 1 of 9") == (1, 9)
    assert find_page_marker("Page 7") == (7, None)
    assert find_page_marker("no page") is None
