import sqlite3

con = sqlite3.connect("test/frauddex.db")
rows = con.execute(
    "SELECT a.action_id, p.claim_id, a.username, a.decision, a.remarks "
    "FROM analyst_actions a JOIN predictions p USING(prediction_id) "
    "ORDER BY a.action_id"
).fetchall()
print("Decisions saved:", len(rows))
for r in rows:
    print(r)
con.close()