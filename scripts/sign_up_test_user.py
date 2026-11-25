"""Create a Firebase email account and print its ID token.

This stands in for the app's sign-up screen while the app isn't built yet.
For an account that already exists, use scripts/get_firebase_token.py.

Usage:
    python -m scripts.sign_up_test_user patient.test@example.com YourPassword
"""
import json
import sys
import urllib.error
import urllib.request

from app.config import settings

if not settings.firebase_web_api_key:
    sys.exit("Set FIREBASE_WEB_API_KEY in .env first.")

if len(sys.argv) != 3:
    sys.exit("Usage: python -m scripts.sign_up_test_user <email> <password>")

email, password = sys.argv[1], sys.argv[2]

url = (
    "https://identitytoolkit.googleapis.com/v1/accounts:signUp"
    f"?key={settings.firebase_web_api_key}"
)
body = json.dumps({"email": email, "password": password, "returnSecureToken": True}).encode()
request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})

try:
    with urllib.request.urlopen(request) as response:
        account = json.load(response)
except urllib.error.HTTPError as error:
    message = json.load(error).get("error", {}).get("message", "unknown error")
    # The most common ones, in plain words
    hints = {
        "EMAIL_EXISTS": "This email already has an account. Use scripts.get_firebase_token instead.",
        "OPERATION_NOT_ALLOWED": "Turn on Email/Password in Firebase: Authentication > Sign-in method.",
    }
    sys.exit(f"Sign-up failed: {hints.get(message, message)}")

print(f"Created {email} (uid {account['localId']})")
print("ID token, valid for 1 hour:")
print(account["idToken"])
