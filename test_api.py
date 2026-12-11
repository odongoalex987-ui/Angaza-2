import json, getpass, urllib.request, urllib.error
URL = "https://angaza-2.onrender.com"
def call(path, body=None, token=None):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + token} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=300) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())
user = input("Username: ").strip()
code, r = call("/login", {"username": user, "password": getpass.getpass("Password: ")})
print("LOGIN:", code, r.get("detail", ""))
if code != 200: raise SystemExit
u = r["user"]; print("  role:", u["role"], "| school:", u["school_id"], "| class:", u["class_id"])
print("Loading class (first time takes 10-30 seconds)...")
code, c = call("/class", token=r["token"])
print("CLASS:", code, c.get("detail", ""))
if code == 200:
    L = c["learners"]; print("  learners:", len(L), "| alerts:", sum(l["alert"] for l in L))
    for l in L[:5]: print(f"  {l['learner_id']:<10} {l['risk']:>3}%  {l['tier']:<8} {l['reason']}")