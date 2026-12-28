from mentat.redact import redact, strip_harness_wrappers


def test_redacts_tokens_keys_and_assignments():
    sample = (
        "ghp_1234567890abcdef1234567890\n"
        "sk-proj-abcdefghijklmnopqrstuvwxyz\n"
        "AKIAIOSFODNN7EXAMPLE\n"
        "password: supersecretvalue\n"
        "Authorization: Bearer abcdefghijklmnop\n"
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAK\n-----END RSA PRIVATE KEY-----"
    )
    cleaned = redact(sample)
    assert "ghp_1234567890" not in cleaned
    assert "sk-proj-" not in cleaned
    assert "AKIAIOSFODNN7EXAMPLE" not in cleaned
    assert "supersecretvalue" not in cleaned
    assert "abcdefghijklmnop" not in cleaned
    assert "MIIEowIBAAK" not in cleaned
    assert "[redacted key]" in cleaned
    assert "[redacted token]" in cleaned


def test_strips_harness_wrappers_and_discards_system_blocks():
    wrapped = "<heartbeat>ok</heartbeat>\n  actual user prompt"
    assert strip_harness_wrappers(wrapped) == "actual user prompt"
    assert strip_harness_wrappers("<system-reminder>ignore me</system-reminder>") == ""
