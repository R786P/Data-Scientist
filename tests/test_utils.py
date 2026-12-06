"""Tests for the small utility modules in ``utils/``."""

from utils import email, pdf_generator
from utils.logging_config import setup_logging


def test_setup_logging_is_idempotent():
    setup_logging()
    setup_logging()


def test_send_report_email_without_credentials_returns_false(monkeypatch):
    monkeypatch.delenv("GMAIL_EMAIL", raising=False)
    monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)
    assert email.send_report_email("a@example.com", "hi", "body") is False


def test_send_report_email_uses_smtp(monkeypatch):
    monkeypatch.setenv("GMAIL_EMAIL", "sender@example.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "app-password")

    class FakeSMTP:
        def __init__(self, host, port):
            self.host = host
            self.port = port
            self.sent = False

        def starttls(self):
            pass

        def login(self, user, password):
            self.user = user

        def send_message(self, message):
            self.sent = True

        def quit(self):
            pass

    monkeypatch.setattr(email.smtplib, "SMTP", FakeSMTP)
    assert email.send_report_email("a@example.com", "hi", "body") is True


def test_generate_pdf_report(tmp_path):
    output = tmp_path / "report.pdf"
    ok = pdf_generator.generate_pdf_report(
        str(output), "a@example.com", "Insight one\nInsight two"
    )
    assert ok is True
    assert output.exists()
    assert output.stat().st_size > 0


def test_generate_pdf_report_invalid_path_returns_false(tmp_path):
    bad = tmp_path / "missing_dir" / "report.pdf"
    assert (
        pdf_generator.generate_pdf_report(
            str(bad), "a@example.com", "x"
        )
        is False
    )
