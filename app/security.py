"""Password hashing (scrypt) and JWT bearer tokens."""
import hashlib
import hmac
import os
import time

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer

from app.config import settings

oauth2 = OAuth2PasswordBearer(tokenUrl="token")


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    salt, digest = stored.split("$")
    actual = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1)
    return hmac.compare_digest(actual.hex(), digest)


def create_token(user_id: int, role: str) -> str:
    claims = {"sub": str(user_id), "role": role, "exp": int(time.time()) + 3600}
    return jwt.encode(claims, settings().jwt_secret, algorithm="HS256")


def current_user(token: str = Depends(oauth2)) -> dict:
    try:
        claims = jwt.decode(token, settings().jwt_secret, algorithms=["HS256"])
    except jwt.PyJWTError as error:
        raise HTTPException(401, "invalid or expired token", {"WWW-Authenticate": "Bearer"}) from error
    return {"id": int(claims["sub"]), "role": claims["role"]}


def require_admin(user: dict = Depends(current_user)) -> dict:
    if user["role"] != "admin":
        raise HTTPException(403, "admin only")
    return user
