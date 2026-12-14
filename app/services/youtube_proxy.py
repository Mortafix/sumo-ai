from os import getenv
from urllib.parse import quote


def youtube_proxy_url() -> str | None:
    host = getenv("PROXY_IP")
    port = getenv("PROXY_PORT")
    if not host or not port:
        return None

    user = getenv("PROXY_USER")
    password = getenv("PROXY_PWD", "")
    auth = f"{quote(user, safe='')}:{quote(password, safe='')}@" if user else ""
    return f"https://{auth}{host}:{port}"
