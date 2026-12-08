"""S4 · Biến thể objective Dr. GRPO (Liu và cộng sự, 2025).

Khác GRPO ở hai điểm:
1. Advantage chỉ trừ trung bình nhóm, không chia std (tránh phóng đại nhóm
   gần zero-std, nơi std nhỏ làm advantage lớn).
2. Loss chia tổng token loss cho hằng số (số completion × max_len), không chia
   cho độ dài từng completion, nên không thiên vị độ dài.
Dùng lại group_advantages(scale="none") của rlvr/objectives.py.
"""

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    return group_advantages(rewards, G, scale="none")[0]


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if type(max_len) is not int or max_len <= 0 or len(per_token) != len(mask):
        raise ValueError("max_len hoặc kích thước không hợp lệ.")
    if not per_token:
        return 0.0
    kept = sum(loss for row, keep in zip(per_token, mask) for loss, bit in zip(row, keep) if bit)
    return float(kept / (len(per_token) * max_len))
