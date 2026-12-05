from fastapi import HTTPException
from .db import one

def require(condition,status,message):
    if not condition:
        raise HTTPException(status_code=status,detail=message)

def actor_role(conn, actor, *roles):
    user=one(conn,'SELECT * FROM users WHERE id=:id',id=actor)
    require(user and user['role'] in roles,403,'Action not permitted')
