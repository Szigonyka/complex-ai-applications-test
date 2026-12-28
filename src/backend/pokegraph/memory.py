from datetime import datetime, timedelta, timezone
from pymongo import MongoClient
class ChatMemory:
    def __init__(self, uri="mongodb://localhost:27017"):
        client = MongoClient(uri)
        self.collection = client["mi_kurzus"]["pokegraph_history"]

    def save(self, session_id, question, answer):
        now = datetime.now(timezone.utc)
        self.collection.insert_many([
            {"session_id": session_id, "role": "user", "content": question, "timestamp": now},
            {"session_id": session_id, "role": "model", "content": answer, "timestamp": now + timedelta(milliseconds=1)},
        ])

    def load(self, session_id, limit=6):
        cursor = self.collection.find({"session_id": session_id}, {"_id": 0, "role": 1, "content": 1})
        latest = cursor.sort("timestamp", -1).limit(limit)
        return list(latest)[::-1]

    def clear(self, session_id):
        self.collection.delete_many({"session_id": session_id})