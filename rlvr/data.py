"""Split tasks and calibrate offline group sampling."""

import json
import re
from itertools import zip_longest

from .prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    # Giữ token khoảng trắng để biết dấu âm có đứng liền literal hay không.
    tokens = re.findall(r"[0-9]+|\s+|.", expr)
    pos = 0

    def peek():
        nonlocal pos
        while pos < len(tokens) and tokens[pos].isspace():
            pos += 1
        return tokens[pos] if pos < len(tokens) else ""

    def binary(operand, operators):
        nonlocal pos
        node = operand()
        while (op := peek()) and op in operators:
            pos += 1
            left, right = node, operand()
            if op != "-":
                left, right = sorted((left, right))
            node = f"({left}{op}{right})"
        return node

    def total():
        return binary(product, ("+", "-"))

    def product():
        return binary(atom, ("*",))

    def atom():
        nonlocal pos
        token = peek()
        pos += 1
        if token == "(":
            node = total()
            if peek() != ")":
                raise ValueError(f"Thiếu ngoặc đóng: {expr!r}")
            pos += 1
            return node
        if token == "-" and pos < len(tokens):
            token += tokens[pos]
            pos += 1
        if not re.fullmatch(r"-?[0-9]+", token):
            raise ValueError(f"Biểu thức sai cú pháp: {expr!r}")
        return str(int(token))

    result = total()
    if peek():
        raise ValueError(f"Biểu thức sai cú pháp: {expr!r}")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    names = ("train_pool", "dev", "heldout")
    for row in rows:
        if not (isinstance(row, dict)
                and all(isinstance(row.get(key), str) and row[key] for key in ("id", "family"))
                and isinstance(row.get("expr"), str)
                and isinstance(row.get("prompt"), list)
                and all(isinstance(message, dict) for message in row["prompt"])
                and row.get("split") in names
                and (row["family"] in heldout_families or row["split"] != "heldout")):
            raise ValueError(f"Dòng sai cấu trúc hoặc split: {row!r}")

    def order(row):
        split = "heldout" if row["family"] in heldout_families else row["split"]
        return (row["id"], -names.index(split),
                json.dumps(row, ensure_ascii=False, sort_keys=True))

    splits = {name: [] for name in names}
    ids, prompts, fingerprints = set(), set(), set()
    for row in sorted(rows, key=order):
        prompt, fingerprint = prompt_hash(row["prompt"]), expr_fingerprint(row["expr"])
        if row["id"] in ids or prompt in prompts or fingerprint in fingerprints:
            continue
        ids.add(row["id"])
        prompts.add(prompt)
        fingerprints.add(fingerprint)
        splits["heldout" if row["family"] in heldout_families else row["split"]].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not 0 <= p <= 1 or type(G) is not int or G < 1:
        raise ValueError("Cần 0 <= p <= 1 và G là int >= 1.")
    return 1.0 if G == 1 else float(p ** G + (1 - p) ** G)


def _check_passrates(passrates: list[dict]) -> None:
    seen = set()
    for row in passrates:
        if not (isinstance(row, dict)
                and all(isinstance(row.get(key), str) and row[key] for key in ("id", "family"))
                and type(row.get("c")) is int and 0 <= row["c"] <= 8
                and ("n" not in row or (type(row["n"]) is int and row["n"] == 8))
                and row["id"] not in seen):
            raise ValueError(f"Dòng passrate sai hoặc trùng ID: {row!r}")
        seen.add(row["id"])


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if (any(type(value) is not int for value in (n, lo, hi)) or n < 0
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("Tham số n, lo, hi hoặc per_family sai.")
    _check_passrates(passrates)
    if n == 0:
        return []
    eligible = sorted((row for row in passrates if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, cần {n}.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    groups = {}
    for row in eligible:
        groups.setdefault(row["family"], []).append(row["id"])
    rounds = zip_longest(*(groups[family] for family in sorted(groups)))
    return [task_id for chunk in rounds for task_id in chunk if task_id is not None][:n]


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    _check_passrates(passrates)
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int >= 1.")
    counts = {row["id"]: row["c"] for row in passrates}
    if len(set(ids)) != len(ids) or any(task_id not in counts for task_id in ids):
        raise ValueError("ID yêu cầu bị lặp hoặc thiếu.")
    probs = [zero_std_prob(counts[task_id] / 8, G) for task_id in ids]
    return sum(probs) / len(probs) if probs else 0.0
