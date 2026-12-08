"""Test cho S3 (JSON verifier) và S4 (Dr. GRPO). Chạy:
python -m pytest submission/stretch -q
"""

import math
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]

from dr_grpo import dr_grpo_advantages, dr_grpo_loss  # noqa: E402
from json_verifier import verify_json  # noqa: E402
from rlvr.objectives import aggregate_loss, group_advantages  # noqa: E402


# ---------- S3 ----------
@pytest.mark.parametrize("text, answer", [
    ('{"net_quantity": 12}', "12"),
    ('  {"net_quantity": -591}\n', "-591"),
    ('{"net_quantity":0}', "0"),
])
def test_json_correct_accepted(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text, answer", [
    ('{"net_quantity": 1, "net_quantity": 12}', "12"),   # khóa trùng: json.loads mặc định lấy giá trị cuối
    ('{"net_quantity": true}', "1"),                     # bool (True == 1 trong Python)
    ('{"net_quantity": false}', "0"),
    ('{"net_quantity": 13}', "12"),                      # sai giá trị
    ('{"net_quantity": 12.0}', "12"),                    # float
    ('{"net_quantity": "12"}', "12"),                    # chuỗi
    ('{"net_quantity": NaN}', "12"),
    ('{"net_quantity": 12, "unit": "kg"}', "12"),        # khóa thừa
    ('[12]', "12"),
    ('Đáp số: {"net_quantity": 12}', "12"),              # có text ngoài JSON
    ('{"net_quantity": 12', "12"),                       # JSON hỏng
])
def test_json_rejects(text, answer):
    assert verify_json(text, answer) == 0.0


def test_json_truncated_rejected():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0


# ---------- S4: tính tay ----------
def test_dr_grpo_advantage_hand():
    # [1,0,0,1]: mean 0.5 -> Dr. GRPO ±0.5; GRPO chia std mẫu 0.57735 -> ±0.866
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]
    grpo = group_advantages([1, 0, 0, 1], 4)[0]
    assert math.isclose(grpo[0], 0.5 / (0.5773502691896258 + 1e-4))


def test_dr_grpo_near_zero_std_not_amplified():
    # Nhóm 7 đúng 1 sai: GRPO phóng advantage của mẫu sai lên -2.47, Dr. GRPO chỉ -0.875
    rewards = [1] * 7 + [0]
    assert math.isclose(dr_grpo_advantages(rewards, 8)[-1], -0.875)
    assert group_advantages(rewards, 8)[0][-1] < -2.4


def test_dr_grpo_loss_hand():
    # [[-1],[1,1,1]], max_len 4: (−1 + 3) / (2 × 4) = 0.25; GRPO 0.0; DAPO 0.5
    per_token, mask = [[-1.0], [1.0, 1.0, 1.0]], [[1], [1, 1, 1]]
    assert dr_grpo_loss(per_token, mask, 4) == 0.25
    assert aggregate_loss(per_token, mask, "grpo") == 0.0
    assert aggregate_loss(per_token, mask, "dapo") == 0.5


def test_dr_grpo_loss_length_unbiased():
    # Cùng loss mỗi token: completion dài đóng góp tỷ lệ với độ dài, không bị chia nhỏ.
    short = dr_grpo_loss([[1.0]], [[1]], 8)
    long_ = dr_grpo_loss([[1.0] * 4], [[1] * 4], 8)
    assert long_ == 4 * short
    assert aggregate_loss([[1.0] * 4], [[1] * 4], "grpo") == aggregate_loss([[1.0]], [[1]], "grpo")


def test_dr_grpo_loss_mask_and_errors():
    assert dr_grpo_loss([[2.0, 5.0]], [[1, 0]], 2) == 1.0
    assert dr_grpo_loss([], [], 4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0]], [[1]], 0)
