import sqlite3

def init_db():
    conn = sqlite3.connect("news.db")
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        news TEXT,
        prediction TEXT,
        confidence REAL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

    conn.commit()
    conn.close()


def insert_data(news, prediction, confidence):
    conn = sqlite3.connect("news.db")
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO history (news, prediction, confidence)
    VALUES (?, ?, ?)
    """, (news, prediction, confidence))

    conn.commit()
    conn.close()


def get_history(limit=5):
    conn = sqlite3.connect("news.db")
    cursor = conn.cursor()

    cursor.execute("""
    SELECT news, prediction, confidence, timestamp
    FROM history
    ORDER BY id DESC
    LIMIT ?
    """, (limit,))

    rows = cursor.fetchall()
    conn.close()

    return rows