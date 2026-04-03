"""
AURA — Alert System
Sends notifications when an accident is detected.
Supports: Console (always), SMS via Twilio (optional), Email via SMTP (optional).
"""

import sys
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config


class AlertSystem:
    """Multi-channel alert dispatcher."""

    def __init__(self):
        """Initialize alert channels based on available configuration."""
        self.channels = ["console"]  # Always available

        # Check Twilio
        self.twilio_client = None
        if config.TWILIO_ACCOUNT_SID and config.TWILIO_AUTH_TOKEN:
            try:
                from twilio.rest import Client
                self.twilio_client = Client(
                    config.TWILIO_ACCOUNT_SID,
                    config.TWILIO_AUTH_TOKEN
                )
                self.channels.append("sms")
                print("[ALERT] [OK] Twilio SMS enabled")
            except ImportError:
                print("[ALERT] [WARN] Twilio package not installed. Install with: pip install twilio")
            except Exception as e:
                print(f"[ALERT] [WARN] Twilio init failed: {e}")
        else:
            print("[ALERT] [INFO] SMS disabled (no Twilio credentials in env)")

        # Check Email
        self.email_enabled = bool(config.EMAIL_USERNAME and config.EMAIL_PASSWORD)
        if self.email_enabled:
            self.channels.append("email")
            print("[ALERT] [OK] Email alerts enabled")
        else:
            print("[ALERT] [INFO] Email disabled (no credentials in env)")

        print(f"[ALERT] Active channels: {self.channels}")

    def send_alert(self, accident_event, severity, confidence=None):
        """
        Send alert through all configured channels.

        Args:
            accident_event: AccidentEvent object
            severity: "LOW", "MEDIUM", or "HIGH"
            confidence: Model confidence (0-1)
        """
        # Update event with severity
        accident_event.severity = severity
        accident_event.confidence = confidence

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Build message
        vehicle_info = ", ".join([
            f"ID:{vid}({cls})"
            for vid, cls in zip(accident_event.vehicle_ids, accident_event.class_names)
        ])

        short_msg = (
            f"[!] AURA ALERT | {severity} severity accident detected | "
            f"Vehicles: {vehicle_info} | Time: {timestamp}"
        )

        detailed_msg = self._build_detailed_message(accident_event, severity, confidence, timestamp)

        # Dispatch to all channels
        for channel in self.channels:
            if channel == "console":
                self._send_console(detailed_msg, severity)
            elif channel == "sms":
                self._send_sms(short_msg)
            elif channel == "email":
                self._send_email(detailed_msg, severity, timestamp)

    def _build_detailed_message(self, event, severity, confidence, timestamp):
        """Build a detailed alert message."""
        conf_str = f"{confidence:.0%}" if confidence else "N/A"
        speeds = ", ".join([f"{s:.1f} px/s" for s in event.speeds_before])

        lines = [
            "+======================================================+",
            "|              [!] AURA ACCIDENT ALERT [!]              |",
            "+======================================================+",
            f"|  Severity    : {severity:>8s}  (Confidence: {conf_str:>4s})    |",
            f"|  Time        : {timestamp:>36s}  |",
            f"|  Frame       : {event.frame_number:>8d}                          |",
            f"|  Vehicles    : {len(event.vehicle_ids):>8d}                          |",
            f"|  IoU Overlap : {event.overlap_iou:>8.3f}                          |",
            "+------------------------------------------------------+",
            f"|  Speeds before impact: {speeds:<30s} |",
            "+======================================================+",
        ]
        return "\n".join(lines)

    def _send_console(self, message, severity):
        """Print alert to console with color coding."""
        colors = {
            "LOW": "\033[93m",      # Yellow
            "MEDIUM": "\033[91m",   # Red
            "HIGH": "\033[1;91m",   # Bold Red
        }
        reset = "\033[0m"
        color = colors.get(severity, "")
        print(f"\n{color}{message}{reset}\n")

    def _send_sms(self, message):
        """Send SMS via Twilio."""
        if not self.twilio_client:
            return

        try:
            sms = self.twilio_client.messages.create(
                body=message,
                from_=config.TWILIO_FROM_NUMBER,
                to=config.TWILIO_TO_NUMBER,
            )
            print(f"[ALERT] [SMS] Sent! SID: {sms.sid}")
        except Exception as e:
            print(f"[ALERT] [ERROR] SMS failed: {e}")

    def _send_email(self, message, severity, timestamp):
        """Send email via SMTP."""
        try:
            msg = MIMEMultipart()
            msg["From"] = config.EMAIL_USERNAME
            msg["To"] = config.EMAIL_TO
            msg["Subject"] = f"AURA Alert: {severity} Severity Accident - {timestamp}"

            msg.attach(MIMEText(message, "plain"))

            with smtplib.SMTP(config.EMAIL_SMTP_SERVER, config.EMAIL_SMTP_PORT) as server:
                server.starttls()
                server.login(config.EMAIL_USERNAME, config.EMAIL_PASSWORD)
                server.send_message(msg)

            print(f"[ALERT] [EMAIL] Sent to {config.EMAIL_TO}")
        except Exception as e:
            print(f"[ALERT] [ERROR] Email failed: {e}")


# ── Quick test ──────────────────────────────────
if __name__ == "__main__":
    from accident.accident_detector import AccidentEvent

    alert = AlertSystem()

    # Mock accident
    event = AccidentEvent(
        vehicle_ids=[1, 2],
        frame_number=150,
        timestamp=1234567890.0,
        bounding_boxes=[(100, 100, 200, 200), (150, 120, 250, 220)],
        class_names=["car", "truck"],
        speeds_before=[120.5, 85.3],
        overlap_iou=0.42,
        direction_changes=[95.0, 45.0],
    )

    alert.send_alert(event, "HIGH", confidence=0.89)
