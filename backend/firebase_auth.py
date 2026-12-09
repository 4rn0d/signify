"""Verification des jetons d identite Firebase (ID tokens), sans dependance.

L app envoie `Authorization: Bearer <jeton>` ; le jeton vient de
`FirebaseAuth.instance.currentUser.getIdToken()`. On le verifie comme le SDK
Admin de Firebase : signature RS256 avec les cles publiques de Google, projet
(aud / iss), dates (exp / iat / auth_time) et utilisateur (sub).

Bibliotheque standard seulement (voir la docstring de server.py) : la
verification RSA PKCS#1 v1.5 tient en quelques lignes avec pow(). On reconstruit
le bloc attendu en entier et on le compare d un bloc, sans l analyser.
"""

import base64
import hashlib
import hmac
import json
import re
import threading
import time
import urllib.request

KEYS_URL = ("https://www.googleapis.com/service_accounts/v1/jwk/"
            "securetoken@system.gserviceaccount.com")
LEEWAY_SECONDS = 60                  # decalage d horloge tolere
KEYS_RETRY_SECONDS = 60              # cle inconnue : pas plus d un rechargement par minute

# DigestInfo DER de SHA-256 (RFC 8017, section 9.2, note 1).
_SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


class AuthError(Exception):
    """Jeton absent ou invalide (401) ; `forbidden` : valide mais refuse (403)."""

    def __init__(self, message, forbidden=False):
        super().__init__(message)
        self.forbidden = forbidden


def _b64url(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _rs256_valid(n, e, signed, signature):
    size = (n.bit_length() + 7) // 8
    if len(signature) != size:
        return False
    value = int.from_bytes(signature, "big")
    if value >= n:
        return False
    block = pow(value, e, n).to_bytes(size, "big")
    digest = _SHA256_DIGEST_INFO + hashlib.sha256(signed).digest()
    expected = b"\x00\x01" + b"\xff" * (size - len(digest) - 3) + b"\x00" + digest
    return hmac.compare_digest(block, expected)


class FirebaseTokenVerifier:
    def __init__(self, project_id, allowed_uids=None, fetch_keys=None):
        self.project_id = project_id
        self.issuer = f"https://securetoken.google.com/{project_id}"
        self.allowed_uids = frozenset(allowed_uids or ())
        self._fetch_keys = fetch_keys or self._download_keys
        self._keys, self._keys_expire, self._keys_tried = {}, 0.0, 0.0
        self._lock = threading.Lock()

    @staticmethod
    def _download_keys():
        with urllib.request.urlopen(KEYS_URL, timeout=10) as response:
            payload = json.load(response)
            match = re.search(r"max-age=(\d+)", response.headers.get("Cache-Control", ""))
        keys = {
            key["kid"]: (int.from_bytes(_b64url(key["n"]), "big"),
                         int.from_bytes(_b64url(key["e"]), "big"))
            for key in payload["keys"] if key.get("kty") == "RSA"
        }
        return keys, int(match.group(1)) if match else 3600

    def _key(self, kid):
        with self._lock:
            now = time.time()
            stale = now >= self._keys_expire
            unknown = kid not in self._keys and now - self._keys_tried >= KEYS_RETRY_SECONDS
            if stale or unknown:
                self._keys_tried = now
                try:
                    self._keys, max_age = self._fetch_keys()
                    self._keys_expire = now + max_age
                except Exception as error:   # reseau : on garde les anciennes cles
                    if not self._keys:
                        raise AuthError(f"cles Firebase injoignables ({error})")
            return self._keys.get(kid)

    def verify(self, authorization):
        """En-tete Authorization -> uid ; leve AuthError sinon."""
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise AuthError("en-tete attendu : Authorization: Bearer <jeton Firebase>")
        try:
            head_b64, body_b64, sig_b64 = token.strip().split(".")
            header = json.loads(_b64url(head_b64))
            claims = json.loads(_b64url(body_b64))
            signature = _b64url(sig_b64)
        except ValueError:
            raise AuthError("jeton mal forme") from None
        if not isinstance(header, dict) or not isinstance(claims, dict):
            raise AuthError("jeton mal forme")

        if header.get("alg") != "RS256":
            raise AuthError("algorithme de jeton refuse")
        key = self._key(header.get("kid"))
        if key is None or not _rs256_valid(*key, f"{head_b64}.{body_b64}".encode("ascii"),
                                           signature):
            raise AuthError("signature du jeton invalide")

        now = time.time()
        if claims.get("aud") != self.project_id or claims.get("iss") != self.issuer:
            raise AuthError("jeton d un autre projet Firebase")
        for name in ("exp", "iat", "auth_time"):
            if not isinstance(claims.get(name), (int, float)):
                raise AuthError(f"jeton sans {name}")
        if claims["exp"] <= now - LEEWAY_SECONDS:
            raise AuthError("jeton expire")
        if claims["iat"] > now + LEEWAY_SECONDS or claims["auth_time"] > now + LEEWAY_SECONDS:
            raise AuthError("jeton emis dans le futur")
        uid = claims.get("sub")
        if not isinstance(uid, str) or not uid or len(uid) > 128:
            raise AuthError("jeton sans utilisateur")

        if self.allowed_uids and uid not in self.allowed_uids:
            raise AuthError("compte non autorise sur ce serveur", forbidden=True)
        return uid
