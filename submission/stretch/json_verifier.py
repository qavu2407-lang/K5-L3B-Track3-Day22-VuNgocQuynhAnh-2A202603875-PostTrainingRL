"""S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng: toàn bộ completion (bỏ whitespace hai đầu) là đúng một object JSON
có đúng một khóa `net_quantity`, giá trị là số nguyên (không phải bool, float,
chuỗi), bằng đáp án. Từ chối: khóa trùng, NaN/Infinity, khóa thừa, completion
bị cắt ngang.
"""

import json


class _Reject(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("duplicate keys")
    return dict(pairs)


def _no_constants(name):
    raise _Reject(f"non-finite constant {name}")


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    if truncated:
        return 0.0
    try:
        data = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                          parse_constant=_no_constants)
        expected = int(answer)
    except (ValueError, TypeError):
        return 0.0
    if not isinstance(data, dict) or set(data) != {"net_quantity"}:
        return 0.0
    value = data["net_quantity"]
    # bool là lớp con của int trong Python: phải loại riêng.
    if type(value) is not int:
        return 0.0
    return float(value == expected)
