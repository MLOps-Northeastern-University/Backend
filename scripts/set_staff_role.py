"""Mark a Firebase account as care-portal staff.

Usage:
    python -m scripts.set_staff_role nurse.test@example.com nurse     # nurse, doctor or admin

Use it for the first admin; after that, admins invite and change staff in the care portal
(/v1/admin/staff), whose role then wins over the one set here.

After running this, sign in again (get a new token) so the token carries the role.
"""
import sys

from firebase_admin import auth

from app.auth import STAFF_ROLES
from app.firebase import init_firebase

email, role = sys.argv[1], sys.argv[2]
if role not in STAFF_ROLES:
    sys.exit(f"Role must be one of: {', '.join(sorted(STAFF_ROLES))}")

init_firebase()
user = auth.get_user_by_email(email)
auth.set_custom_user_claims(user.uid, {"role": role})
print(f"{email} is now a {role}. Get a new token to use the role.")
