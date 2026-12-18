from aiohttp import web


def error(message, status=503):
    retry = status in (429, 503, 504)
    return web.json_response(
        {
            "error": {
                "message": message,
                "type": "aimgr_error",
                "status": status,
                "retryable": retry,
            }
        },
        status=status,
        headers={"Retry-After": "1"} if retry else {},
    )
