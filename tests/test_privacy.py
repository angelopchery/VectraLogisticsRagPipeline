import pytest

from vectra_rag.privacy import redact

ANAND = ("Hi, I'm Anand Sharma (anand.sharma@vectralogistics.example, +91 9876543210). "
         "Company mail doesn't show up in my iPhone's built-in Mail app. How do I fix it?")


def test_sample_question_is_fully_masked():
    text, found = redact(ANAND)
    assert text.startswith("Hi, I'm [NAME] ([EMAIL], [PHONE]).")
    assert found == ["EMAIL", "NAME", "PHONE"]
    for value in ("Anand", "Sharma", "anand.sharma", "9876543210"):
        assert value not in text


@pytest.mark.parametrize("raw, expected", [
    ("My name is Priya Nair, ID VX12345, reset isn't working", "My name is [NAME], ID [EMPLOYEE_ID], reset isn't working"),
    ("call me on 98765-43210", "call me on [PHONE]"),
    ("ZenTunnel shows ZT-401", "ZenTunnel shows ZT-401"),                      # error codes are not phone numbers
    ("error 0x80070005 when updating", "error 0x80070005 when updating"),
    ("UDP 51820 is blocked", "UDP 51820 is blocked"),
])
def test_redaction_rules(raw, expected):
    assert redact(raw)[0] == expected
