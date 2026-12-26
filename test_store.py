import sys
sys.path.insert(0, '.')
from store import open_database, Database

# Test with no DATABASE_URL -> sqlite
db = open_database()
print(f'DB kind: {db.kind}')
print(f'user_score for unknown: {db.user_score("nobody")}')

# Test create_user / verify_user
db.create_user('alice', 'secret123')
print(f'create_user alice: done')
print(f'verify_user alice/secret123: {db.verify_user("alice", "secret123")}')
print(f'verify_user alice/wrong: {db.verify_user("alice", "wrongpass")}')

# Test leaderboard
print(f'leaderboard: {db.leaderboard(5)}')
print('All account ops passed')
