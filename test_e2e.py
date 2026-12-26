"""End-to-end test: register/login/logout, play a full game, learner pickup."""
import json, time, urllib.request, http.cookiejar, secrets, os

BASE = os.environ.get("C4_TEST_BASE", "http://127.0.0.1:8321")
U = "tester" + secrets.token_hex(2)
UWEAK = "weak" + secrets.token_hex(2)

def make_client():
    jar = http.cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

def call(op, path, body=None, code=200):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if body is not None else "GET",
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        r = op.open(req)
        got, payload = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        got, payload = e.code, json.loads(e.read())
    assert got == code, f"{path}: got {got} expected {code}: {payload}"
    return payload

# 1. register
c1 = make_client()
r = call(c1, "/api/register", {"username": U, "password": "pass123"}, 200)
assert r["user"] == U, r
print("register:", r["user"], "OK")

# duplicate register -> 409
r = call(c1, "/api/register", {"username": U, "password": "pass999"}, 409)
print("duplicate register rejected: OK")

# weak password -> 400
c2 = make_client()
r = call(c2, "/api/register", {"username": UWEAK, "password": "ab"}, 400)
print("short password rejected: OK")

# 2. login with wrong password
c3 = make_client()
r = call(c3, "/api/login", {"username": U, "password": "WRONG"}, 401)
print("wrong password rejected: OK")

# 3. correct login
c3 = make_client()
r = call(c3, "/api/login", {"username": U, "password": "pass123"}, 200)
assert r["user"] == U
print("login OK")

# 4. /api/me reflects the session
r = call(c3, "/api/me")
assert r["signed_in"] and r["user"] == U, r
print("/api/me: OK")

# 5. play a full game as the signed-in account
st = call(c3, "/api/reset", {"first": "player", "difficulty": "easy"})
assert st["your_turn"] and st["name"] == U
while st["outcome"] is None:
    if st["your_turn"]:
        col = st["board"]["legal_moves"][-1]
        st = call(c3, "/api/move", {"col": col})
        if st["outcome"] is None:        # player move didn't end the game
            assert st["ai_turn"]         # the AI reply is not bundled in yet
            st = call(c3, "/api/ai_move", {})
moves = st["board"]["history"]
print(f"game finished: {st['outcome']}, {len(moves)} moves")

# 6. leaderboard + history under the account name
r = call(c3, "/api/leaderboard")
names = [row["user_id"] for row in r["leaderboard"]]
assert U in names, names
print("leaderboard has account: OK")

r = call(c3, "/api/history")
assert len(r["games"]) >= 1, r
print(f"history rows: {len(r['games'])}")

# 7. learner picked up the game
time.sleep(1)
a = json.loads(urllib.request.urlopen(BASE + "/api/about").read())
print("learner status:", a["learner"])
assert a["learner"]["new_games"] >= 1 or a["learner"]["buffer"] >= 1

# 8. logout
c4 = make_client()
call(c4, "/api/login", {"username": U, "password": "pass123"})
r = call(c4, "/api/logout", {})
assert r["user"] is None
r = call(c4, "/api/me")
assert not r["signed_in"]
print("logout: OK")

# 9. guest still works without an account
c5 = make_client()
st = call(c5, "/api/state")
assert st["name"] == "anonymous"
print("guest session: OK")

print("ALL E2E TESTS PASSED")
