"""Sign in to Firebase with an email test account and print an ID token.

This stands in for the app's sign-in screen while the app isn't built yet.
Google sign-in gives the app the same kind of token, so the API treats
both the same.

Usage:
    python -m scripts.get_firebase_token patient.test@example.com YourPassword
"""
import json
import sys
import urllib.error
import urllib.request

from app.config import settings

if not settings.firebase_web_api_key:
    sys.exit("Set FIREBASE_WEB_API_KEY in .env first.")

email, password = sys.argv[1], sys.argv[2]

url = (
    "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword"
    f"?key={settings.firebase_web_api_key}"
)
body = json.dumps({"email": email, "password": password, "returnSecureToken": True}).encode()
request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})

try:
    with urllib.request.urlopen(request) as response:
        print(json.load(response)["idToken"])
except urllib.error.HTTPError as error:
    message = json.load(error).get("error", {}).get("message", "unknown error")
    sys.exit(f"Sign-in failed: {message}")
