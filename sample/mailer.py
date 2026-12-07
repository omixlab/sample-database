"""
Standard-library SMTP mailer for transactional emails (password recovery & account activation
via UFPel SMTP).

Reads configuration from environment variables (loading ``.env`` lazily via ``python-dotenv``
when installed) and defaults to UFPel's STARTTLS submission server:

* ``SMTP_HOST`` (default: ``smtps.ufpel.edu.br``)
* ``SMTP_PORT`` (default: ``587``)
* ``SMTP_USE_TLS`` (default: ``1`` — STARTTLS on port 587)
* ``SMTP_USE_SSL`` (default: ``0`` — implicit TLS on port 465)
* ``SMTP_USERNAME`` (e.g. ``noreply-omixlab``)
* ``SMTP_PASSWORD`` (UFPel Webmail password; never logged)
* ``SMTP_FROM`` (defaults to ``sAMPle <noreply-omixlab@ufpel.edu.br>``)
"""
from email.message import EmailMessage
import html
import logging
import os
import smtplib
import ssl
from typing import Any, Dict, Optional

logger = logging.getLogger("sample.mailer")

DEFAULT_SMTP_HOST = "smtps.ufpel.edu.br"
DEFAULT_SMTP_PORT = 587
DEFAULT_PUBLIC_URL = "https://sample-database.com.br"


class MailerError(Exception):
    """Raised when SMTP is unconfigured or delivery fails."""


def _load_dotenv_if_needed() -> None:
    if os.environ.get("SMTP_PASSWORD"):
        return
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def _truthy(value: Optional[str], default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def smtp_config() -> Dict[str, Any]:
    """Returns the effective SMTP settings (never logs or exposes the password in errors)."""
    _load_dotenv_if_needed()
    host = (os.environ.get("SMTP_HOST") or DEFAULT_SMTP_HOST).strip()
    try:
        port = int((os.environ.get("SMTP_PORT") or str(DEFAULT_SMTP_PORT)).strip())
    except ValueError:
        port = DEFAULT_SMTP_PORT
    use_ssl = _truthy(os.environ.get("SMTP_USE_SSL"), default=(port == 465))
    use_tls = _truthy(os.environ.get("SMTP_USE_TLS"), default=(not use_ssl))
    username = (os.environ.get("SMTP_USERNAME") or "").strip()
    password = os.environ.get("SMTP_PASSWORD") or ""
    default_from = (
        f"sAMPle <{username}>"
        if ("@" in username)
        else "sAMPle <noreply-omixlab@ufpel.edu.br>"
    )
    sender = (os.environ.get("SMTP_FROM") or "").strip() or default_from
    try:
        timeout = float((os.environ.get("SMTP_TIMEOUT") or "8").strip())
    except ValueError:
        timeout = 8.0
    # Two different timeouts, because the two phases have very different cost profiles.
    #
    # Connecting, STARTTLS and AUTH against a reachable server are fast (measured at 0.07 s
    # end-to-end), so the preflight can fail quickly and keep an unreachable server from holding
    # a request open long enough for Cloudflare to cut it.
    #
    # Delivery is not fast. This submission server verifies the recipient before accepting it,
    # and that callout takes as long as the recipient's provider takes to answer -- measured at
    # 10.1 s for a gmail.com address against 0.0 s for a domain it already knows. A send timeout
    # shorter than that turns a slow success into a failure, which is exactly what an 8 s value
    # did. The send therefore gets its own, much longer budget; it only runs after the preflight
    # has already shown the server is reachable, so the worst case stays far below the proxy
    # limit.
    try:
        send_timeout = float((os.environ.get("SMTP_SEND_TIMEOUT") or "45").strip())
    except ValueError:
        send_timeout = 45.0
    return {
        "host": host,
        "port": port,
        "use_tls": use_tls,
        "use_ssl": use_ssl,
        "username": username,
        "password": password,
        "sender": sender,
        "timeout": timeout,
        "send_timeout": send_timeout,
    }


def smtp_configured() -> bool:
    """Returns ``True`` when SMTP host, username, and password are all configured."""
    cfg = smtp_config()
    return bool(cfg["host"] and cfg["username"] and cfg["password"])


def smtp_preflight(timeout: Optional[float] = None) -> None:
    """
    Opens, authenticates and closes an SMTP session without sending anything.

    Exists so a caller can establish that delivery is possible *before* it starts a database
    transaction it would otherwise have to hold open across the whole SMTP conversation. On a
    host that cannot reach the submission port this fails after a single short timeout instead
    of blocking the request long enough for an upstream proxy to cut the connection.

    :param timeout: Per-operation socket timeout; the configured default when omitted.
    :raises MailerError: When SMTP is unconfigured, unreachable, or rejects the credentials.
    """
    cfg = smtp_config()
    if not cfg["host"] or not cfg["username"] or not cfg["password"]:
        raise MailerError(
            "Email delivery is not configured on this server (missing SMTP_USERNAME or SMTP_PASSWORD)."
        )
    limit = float(timeout if timeout is not None else cfg["timeout"])
    ssl_context = ssl.create_default_context()
    try:
        if cfg["use_ssl"]:
            with smtplib.SMTP_SSL(cfg["host"], cfg["port"], timeout=limit,
                                  context=ssl_context) as server:
                server.ehlo()
                server.login(cfg["username"], cfg["password"])
        else:
            with smtplib.SMTP(cfg["host"], cfg["port"], timeout=limit) as server:
                server.ehlo()
                if cfg["use_tls"]:
                    server.starttls(context=ssl_context)
                    server.ehlo()
                server.login(cfg["username"], cfg["password"])
    except Exception as exc:
        logger.error("SMTP preflight failed via %s:%s: %s", cfg["host"], cfg["port"], exc)
        raise MailerError(
            f"Could not reach the mail server at {cfg['host']}:{cfg['port']}."
        ) from exc


def _render_sample_email_html(
    *,
    preheader: str,
    badge: str,
    title: str,
    greeting_name: str,
    body_html: str,
    cta_label: Optional[str] = None,
    cta_url: Optional[str] = None,
    fallback_url: Optional[str] = None,
    footnote: Optional[str] = None,
) -> str:
    """
    Renders a responsive, email-client-safe HTML message matching the sAMPle web portal's
    sky-teal-slate aesthetic (``#0284c7`` -> ``#0f766e``, rounded glass-inspired card on
    ``#f1f5f9`` canvas, dark-slate ``#0f172a`` code accents).
    """
    safe_preheader = html.escape(preheader)
    safe_badge = html.escape(badge)
    safe_title = html.escape(title)
    safe_name = html.escape(greeting_name)
    public_url = (os.environ.get("SAMPLE_PUBLIC_URL") or DEFAULT_PUBLIC_URL).strip().rstrip("/")
    safe_public_url = html.escape(public_url)

    cta_block = ""
    if cta_label and cta_url:
        safe_cta_label = html.escape(cta_label)
        safe_cta_url = html.escape(cta_url)
        cta_block = (
            "<table role='presentation' cellspacing='0' cellpadding='0' border='0' "
            "style='margin: 24px 0;'><tr><td align='center' style='border-radius: 10px; "
            "background: linear-gradient(135deg, #0ea5e9, #0d9488); background-color: #0284c7;'>"
            f"<a href='{safe_cta_url}' target='_blank' rel='noopener noreferrer' "
            "style='display: inline-block; padding: 13px 28px; font-size: 15px; font-weight: 600; "
            "color: #ffffff; text-decoration: none; border-radius: 10px; letter-spacing: 0.01em;'>"
            f"{safe_cta_label}</a></td></tr></table>"
        )

    fallback_block = ""
    if fallback_url:
        safe_fb = html.escape(fallback_url)
        fallback_block = (
            "<div style='background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; "
            "padding: 12px 14px; margin: 18px 0 0 0;'>"
            "<p style='margin: 0 0 6px 0; font-size: 12px; font-weight: 600; color: #475569; "
            "text-transform: uppercase; letter-spacing: 0.04em;'>Direct Link</p>"
            f"<p style='margin: 0; font-size: 12px; line-height: 1.5; word-break: break-all;'>"
            f"<a href='{safe_fb}' style='color: #0284c7; text-decoration: underline;'>{safe_fb}</a>"
            "</p></div>"
        )

    footnote_block = ""
    if footnote:
        footnote_block = (
            f"<p style='margin: 20px 0 0 0; font-size: 13px; line-height: 1.6; color: #64748b;'>"
            f"{html.escape(footnote)}</p>"
        )

    return (
        "<!DOCTYPE html>"
        "<html lang='en'><head><meta charset='UTF-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1.0'>"
        f"<title>{safe_title}</title></head>"
        "<body style='margin: 0; padding: 0; background-color: #f1f5f9; "
        "font-family: Outfit, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; "
        "color: #0f172a; -webkit-font-smoothing: antialiased;'>"
        f"<div style='display: none; max-height: 0; overflow: hidden; opacity: 0;'>{safe_preheader}</div>"
        "<table role='presentation' width='100%' cellspacing='0' cellpadding='0' border='0' "
        "style='background-color: #f1f5f9; padding: 32px 16px;'>"
        "<tr><td align='center'>"
        "<table role='presentation' width='100%' cellspacing='0' cellpadding='0' border='0' "
        "style='max-width: 580px; background-color: #ffffff; border: 1px solid #e2e8f0; "
        "border-radius: 16px; overflow: hidden; box-shadow: 0 8px 28px rgba(15, 23, 42, 0.08);'>"
        # Brand header banner matching sAMPle's sky -> teal gradient
        "<tr><td style='background: linear-gradient(135deg, #0284c7, #0f766e); "
        "background-color: #0284c7; padding: 26px 32px;'>"
        "<table role='presentation' width='100%' cellspacing='0' cellpadding='0' border='0'>"
        "<tr><td align='left'>"
        "<span style='font-size: 26px; font-weight: 800; color: #ffffff; letter-spacing: -0.02em;'>sAMPle</span>"
        "<div style='font-size: 12px; color: rgba(255,255,255,0.88); margin-top: 2px;'>"
        "Antimicrobial Peptide Knowledgebase &amp; Modeling Platform</div>"
        "</td><td align='right' valign='middle'>"
        f"<span style='display: inline-block; background-color: rgba(255,255,255,0.18); "
        "border: 1px solid rgba(255,255,255,0.32); color: #ffffff; font-size: 11px; "
        f"font-weight: 600; padding: 5px 11px; border-radius: 999px; letter-spacing: 0.04em; "
        f"text-transform: uppercase;'>{safe_badge}</span>"
        "</td></tr></table></td></tr>"
        # Body content
        "<tr><td style='padding: 30px 32px 26px 32px;'>"
        f"<h1 style='margin: 0 0 14px 0; font-size: 21px; font-weight: 700; color: #0f172a;'>{safe_title}</h1>"
        f"<p style='margin: 0 0 14px 0; font-size: 15px; line-height: 1.65; color: #334155;'>"
        f"Hello <strong style='color: #0f172a;'>{safe_name}</strong>,</p>"
        f"{body_html}"
        f"{cta_block}"
        f"{fallback_block}"
        f"{footnote_block}"
        "</td></tr>"
        # Footer
        "<tr><td style='background-color: #f8fafc; border-top: 1px solid #e2e8f0; "
        "padding: 18px 32px; text-align: center;'>"
        "<p style='margin: 0 0 4px 0; font-size: 12px; font-weight: 600; color: #475569;'>"
        "sAMPle Platform &middot; OmixLab &middot; Universidade Federal de Pelotas (UFPel)</p>"
        f"<p style='margin: 0; font-size: 12px; color: #64748b;'>"
        f"<a href='{safe_public_url}' style='color: #0284c7; text-decoration: none;'>{safe_public_url}</a>"
        " &middot; Automated message, please do not reply directly.</p>"
        "</td></tr>"
        "</table>"
        "</td></tr></table></body></html>"
    )


def send_email(
    to_email: str,
    subject: str,
    text_body: str,
    html_body: Optional[str] = None,
) -> None:
    """
    Sends a plain-text (and optional HTML) email via the configured SMTP server.

    :raises MailerError: When credentials are missing or the SMTP server rejects delivery.
    """
    cfg = smtp_config()
    if not cfg["host"] or not cfg["username"] or not cfg["password"]:
        raise MailerError(
            "Email delivery is not configured on this server (missing SMTP_USERNAME or SMTP_PASSWORD)."
        )

    recipient = (to_email or "").strip()
    if not recipient or "@" not in recipient:
        raise MailerError("Recipient email address is invalid.")

    msg = EmailMessage()
    msg["From"] = cfg["sender"]
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.set_content(text_body)
    if html_body:
        msg.add_alternative(html_body, subtype="html")

    ssl_context = ssl.create_default_context()
    try:
        if cfg["use_ssl"]:
            with smtplib.SMTP_SSL(
                cfg["host"], cfg["port"], timeout=cfg["send_timeout"], context=ssl_context
            ) as server:
                server.ehlo()
                server.login(cfg["username"], cfg["password"])
                server.send_message(msg)
        else:
            with smtplib.SMTP(cfg["host"], cfg["port"], timeout=cfg["send_timeout"]) as server:
                server.ehlo()
                if cfg["use_tls"]:
                    server.starttls(context=ssl_context)
                    server.ehlo()
                server.login(cfg["username"], cfg["password"])
                server.send_message(msg)
        logger.info("Sent email %r to %s via %s:%s", subject, recipient, cfg["host"], cfg["port"])
    except Exception as exc:
        logger.error("SMTP delivery to %s failed via %s:%s: %s",
                     recipient, cfg["host"], cfg["port"], exc)
        raise MailerError(f"Unable to send message to {recipient}.") from exc


def send_password_recovery_otp_email(
    *,
    to_email: str,
    full_name: str,
    username: str,
    otp: str,
    login_url: str,
) -> None:
    """Sends a sAMPle-styled password-recovery email containing a One-Time Password (OTP)."""
    display_name = full_name or username
    safe_user = html.escape(username)
    safe_otp = html.escape(otp)
    subject = "sAMPle — Your One-Time Password"
    text_body = (
        f"Hello {display_name},\n\n"
        f"We received a password recovery request for your sAMPle account ({username}).\n\n"
        f"Your temporary One-Time Password (OTP) is:\n"
        f"  {otp}\n\n"
        f"Sign in at {login_url} using your username ({username}) and this One-Time Password. "
        f"You will be required to choose a new personal password immediately upon signing in.\n\n"
        f"All previous sessions have been revoked for your security. If you did not request this "
        f"reset, please sign in with this OTP and set a new strong password immediately.\n\n"
        f"— sAMPle Platform (OmixLab / UFPel)\n"
    )
    body_html = (
        f"<p style='margin: 0 0 14px 0; font-size: 15px; line-height: 1.65; color: #334155;'>"
        f"We received a password recovery request for your sAMPle account "
        f"(<code style='background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 5px; "
        f"padding: 2px 6px; font-size: 13px; color: #0284c7;'>{safe_user}</code>).</p>"
        "<p style='margin: 0 0 10px 0; font-size: 14px; font-weight: 600; color: #0f172a;'>"
        "Your temporary One-Time Password (OTP):</p>"
        "<div style='background: #0a0f1d; border: 1px solid rgba(14, 165, 233, 0.45); "
        "border-radius: 12px; padding: 18px 20px; text-align: center; margin: 0 0 18px 0;'>"
        f"<span style='font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; "
        f"font-size: 22px; font-weight: 700; letter-spacing: 0.08em; color: #38bdf8;'>{safe_otp}</span>"
        "</div>"
        "<div style='background-color: #f0f9ff; border-left: 4px solid #0284c7; "
        "border-radius: 6px; padding: 12px 14px; margin: 0 0 6px 0;'>"
        "<p style='margin: 0; font-size: 13px; line-height: 1.55; color: #0c4a6e;'>"
        "<strong>First-login security step:</strong> As soon as you sign in with this temporary "
        "password, sAMPle will prompt you to replace it with your own personal password. "
        "All previous sessions have been signed out automatically.</p></div>"
    )
    html_body = _render_sample_email_html(
        preheader=f"Your temporary One-Time Password for sAMPle account {username}.",
        badge="Password Recovery",
        title="One-Time Password Issued",
        greeting_name=display_name,
        body_html=body_html,
        cta_label="Sign In to sAMPle",
        cta_url=login_url,
        fallback_url=login_url,
        footnote=(
            "If you did not request a password reset, please sign in using the OTP above and "
            "immediately set a new strong password, or notify an administrator."
        ),
    )
    send_email(to_email, subject, text_body, html_body=html_body)


def send_account_activation_email(
    *,
    to_email: str,
    full_name: str,
    username: str,
    activation_url: str,
    expires_hours: int = 24,
) -> None:
    """Sends a sAMPle-styled email containing the 24-hour account activation link."""
    display_name = full_name or username
    safe_user = html.escape(username)
    subject = "sAMPle — Activate Your Account"
    text_body = (
        f"Hello {display_name},\n\n"
        f"Thank you for registering a sAMPle account ({username}).\n\n"
        f"To activate your account, please open the link below within {expires_hours} hours:\n"
        f"{activation_url}\n\n"
        f"Your account cannot be used to sign in until it is activated. If you did not create this "
        f"account, you can safely ignore this message.\n\n"
        f"— sAMPle Platform (OmixLab / UFPel)\n"
    )
    body_html = (
        f"<p style='margin: 0 0 14px 0; font-size: 15px; line-height: 1.65; color: #334155;'>"
        f"Thank you for registering on <strong>sAMPle</strong> with username "
        f"<code style='background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 5px; "
        f"padding: 2px 6px; font-size: 13px; color: #0f766e;'>{safe_user}</code>.</p>"
        f"<p style='margin: 0 0 6px 0; font-size: 15px; line-height: 1.65; color: #334155;'>"
        f"To confirm your email address and activate your account, click the button below within "
        f"<strong>{expires_hours} hours</strong>. Once activated, you can sign in to submit "
        f"peptides, biological activities, and primary research PDFs.</p>"
    )
    html_body = _render_sample_email_html(
        preheader=f"Activate your sAMPle account ({username}) within {expires_hours} hours.",
        badge="Account Activation",
        title="Verify Your Email to Activate",
        greeting_name=display_name,
        body_html=body_html,
        cta_label="Activate My Account",
        cta_url=activation_url,
        fallback_url=activation_url,
        footnote=(
            "This activation link can only be used once. If you did not register an account on "
            "sAMPle, you can safely ignore this email."
        ),
    )
    send_email(to_email, subject, text_body, html_body=html_body)


def send_password_reset_email(
    *,
    to_email: str,
    full_name: str,
    username: str,
    reset_url: str,
    expires_minutes: int = 30,
) -> None:
    """Sends a sAMPle-styled password-recovery email containing a single-use reset link."""
    display_name = full_name or username
    safe_user = html.escape(username)
    subject = "sAMPle — Password Recovery"
    text_body = (
        f"Hello {display_name},\n\n"
        f"We received a request to reset the password for your sAMPle account ({username}).\n\n"
        f"Use the link below within {expires_minutes} minutes to set a new password:\n"
        f"{reset_url}\n\n"
        f"This link can only be used once. If you did not request a password reset, you can "
        f"safely ignore this email — your password will remain unchanged.\n\n"
        f"— sAMPle Platform (OmixLab / UFPel)\n"
    )
    body_html = (
        f"<p style='margin: 0 0 14px 0; font-size: 15px; line-height: 1.65; color: #334155;'>"
        f"We received a request to reset the password for your sAMPle account "
        f"(<code style='background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 5px; "
        f"padding: 2px 6px; font-size: 13px; color: #0284c7;'>{safe_user}</code>).</p>"
        f"<p style='margin: 0 0 6px 0; font-size: 15px; line-height: 1.65; color: #334155;'>"
        f"Click the button below within <strong>{expires_minutes} minutes</strong> to choose a new "
        f"password.</p>"
    )
    html_body = _render_sample_email_html(
        preheader=f"Reset your sAMPle password for {username} (valid for {expires_minutes} minutes).",
        badge="Password Recovery",
        title="Reset Your Password",
        greeting_name=display_name,
        body_html=body_html,
        cta_label="Reset My Password",
        cta_url=reset_url,
        fallback_url=reset_url,
        footnote=(
            "This link is valid for one use only. If you did not request a password reset, you can "
            "safely ignore this email — your password will remain unchanged."
        ),
    )
    send_email(to_email, subject, text_body, html_body=html_body)
