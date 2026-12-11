import api, getpass, secrets
u = input("Username: ").strip().lower()
if not len(api.q("SELECT username FROM users WHERE username=?", (u,))):
    print("No user called", u); raise SystemExit
pw = getpass.getpass("New password (letters and numbers only): ")
if pw != getpass.getpass("Repeat it: ") or len(pw) < 8:
    print("The two passwords differ or are shorter than 8 characters. Nothing changed."); raise SystemExit
s = secrets.token_hex(16)
api.ex("UPDATE users SET pw_salt=?, pw_hash=? WHERE username=?", (s, api._hash(pw, s), u))
row = api.q("SELECT pw_salt, pw_hash FROM users WHERE username=?", (u,)).iloc[0]
print("Password updated and verified" if api._hash(pw, row.pw_salt) == row.pw_hash else "Update FAILED")