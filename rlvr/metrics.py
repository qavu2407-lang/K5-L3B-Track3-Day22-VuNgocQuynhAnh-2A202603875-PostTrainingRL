"""Pass-at-k and paired, family-stratified intervals."""

import random
from collections import defaultdict
from math import ceil, comb, fsum, isfinite
from statistics import fmean


def _text(value) -> bool:
    return isinstance(value, str) and bool(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (all(type(value) is int for value in (n, c, k)) and 1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần int với 1 <= k <= n và 0 <= c <= n.")
    # comb(n - c, k) = 0 khi n - c < k.
    return 1.0 - comb(n - c, k) / comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (all(isinstance(data, dict) for data in (a, b, families))
            and a and a.keys() == b.keys() == families.keys()
            and all(_text(key) and _text(families[key]) for key in a)
            and all(type(value) in (int, float) and isfinite(value)
                    for value in (*a.values(), *b.values()))
            and type(iters) is int and iters > 0 and type(seed) is int):
        raise ValueError("a, b, families, iters hoặc seed không hợp lệ.")
    groups = defaultdict(list)
    for key in sorted(a):
        groups[families[key]].append(a[key] - b[key])
    strata = [groups[family] for family in sorted(groups)]
    rng = random.Random(seed)
    means = sorted(
        fsum(deltas[rng.randrange(len(deltas))] for deltas in strata for _ in deltas) / len(a)
        for _ in range(iters)
    )
    point = fsum(delta for deltas in strata for delta in deltas) / len(a)
    return point, means[ceil(0.025 * iters) - 1], means[ceil(0.975 * iters) - 1]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not (isinstance(k_list, (list, tuple)) and all(type(k) is int and k > 0 for k in k_list)
            and len(set(k_list)) == len(k_list)):
        raise ValueError("k_list phải gồm các int dương không trùng.")
    pairs = defaultdict(list)
    for row in rows:
        if not (isinstance(row, dict)
                and all(_text(row.get(key)) for key in ("checkpoint", "family", "id"))
                and all(type(row.get(key)) is bool for key in ("greedy", "formatted", "truncated"))
                and all(type(row.get(key)) is int and row[key] >= 0
                        for key in ("sample_idx", "correct", "length"))
                and row["correct"] <= 1):
            raise ValueError(f"Dòng sai schema: {row!r}")
        pairs[row["checkpoint"], row["id"]].append(row)
    for pair, group in pairs.items():
        sampled = sum(not row["greedy"] for row in group)
        if (len({row["family"] for row in group}) != 1 or len(group) - sampled != 1
                or len({row["sample_idx"] for row in group}) != len(group)
                or sampled < max((1, *k_list))):
            raise ValueError(f"Cặp checkpoint và id sai: {pair}")

    def scores(groups):
        flat = [row for group in groups for row in group]
        result = {}
        for k in k_list:
            result[f"pass_at_{k}"] = fmean(
                pass_at_k(len(sampled), sum(sampled), k)
                for sampled in ([row["correct"] for row in group if not row["greedy"]]
                                for group in groups))
        result["greedy_accuracy"] = fmean(row["correct"] for row in flat if row["greedy"])
        result["format_rate"] = fmean(row["formatted"] for row in flat)
        result["truncation_rate"] = fmean(row["truncated"] for row in flat)
        result["mean_length"] = fmean(row["length"] for row in flat)
        return result

    checkpoints = defaultdict(lambda: defaultdict(list))
    for (checkpoint, _), group in sorted(pairs.items()):
        checkpoints[checkpoint][group[0]["family"]].append(group)
    return {
        checkpoint: scores([group for groups in by_family.values() for group in groups])
        | {"by_family": {family: scores(by_family[family]) for family in sorted(by_family)}}
        for checkpoint, by_family in checkpoints.items()
    }
