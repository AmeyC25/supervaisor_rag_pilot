import aiosqlite
import json
from typing import Optional
from .models import FilterState

class ConversationMemory:
    def __init__(self, db_path: str = "memory.db"):
        self.db_path = db_path
    
    async def initialize(self):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    filters_json TEXT NOT NULL,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            await db.commit()
    
    async def get_filters(self, conversation_id: str) -> FilterState:
        """Retrieve cached filters"""
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT filters_json FROM conversations WHERE conversation_id = ?",
                (conversation_id,)
            ) as cursor:
                row = await cursor.fetchone()
                if row:
                    return FilterState(**json.loads(row[0]))
        
        return FilterState()
    
    async def save_filters(self, conversation_id: str, filters: FilterState):
        """Save filters atomically"""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT OR REPLACE INTO conversations (conversation_id, filters_json) VALUES (?, ?)",
                (conversation_id, json.dumps(filters.model_dump()))
            )
            await db.commit()