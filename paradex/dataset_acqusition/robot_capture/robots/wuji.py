MODES = {"optimization": "wuji", "direct": "wuji_direct", "hybrid": "wuji_hybrid"}


def resolve(method):
    if method not in MODES:
        raise ValueError("Wuji retargeting must be optimization, direct or hybrid")
    return MODES[method]
