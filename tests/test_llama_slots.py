"""Check the b4713 server evidence used by the HTTP audit."""

from examples.llama_slots import decode_widths


def test_decode_counts_require_distinct_slots_and_no_prompt_tokens() -> None:
    first = b"slot update_slots: id  0 | task 9 | slot decode token, n_ctx = 1024"
    other = b"slot update_slots: id  3 | task 8 | slot decode token, n_ctx = 1024"
    pair = b"srv  update_slots: decoding batch, n_tokens = 2"
    solo = b"srv  update_slots: decoding batch, n_tokens = 1"
    log = [
        pair,  # A two-token prefill.
        first,
        pair,  # A decode step sharing a batch with a prompt token.
        first,
        first,
        pair,  # Duplicate slot.
        other,
        b"slot process_toke: next token: '\xff'",
        first,
        pair,
        first,
        solo,
    ]
    assert decode_widths(log) == {1: 1, 2: 1}
