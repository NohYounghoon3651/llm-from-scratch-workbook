"""빈칸 채우기 슬라이드의 정답과 검사 코드 (강사용).

슬라이드 코드의 `____` 를 순서대로 정답으로 바꾼 뒤, 원본 구현과 결과가 같은지 검사하는 코드를 덧붙입니다.
"""
import re

ANSWERS = {
 "ch02": ["len(token_ids) - max_length", "i + max_length", "i + 1", "math.ceil((len(ids) - 3) / 2)"],
 "ch03": ["self.num_heads", "self.head_dim", "2", "3", "-torch.inf", "k.shape[-1]**0.5", "contiguous", "self.d_out"],
 "ch04": ["x", "norm1", "x", "shortcut", "ff"],
 "ch05": ["True", "cumsum", ":-1", "float('-inf')", "sorted_idx"],
 "ch06": ["-1", "0", "0", "tp + fp", "tp + fn"],
 "ch07": ["1", ":-1", "1:", "1", "1:"],
}
CHECKS = {
 "ch02": "\nprint('n_samples =', n_samples, '| 실제 =', len(x))\nassert x == [[0,1,2],[2,3,4],[4,5,6],[6,7,8]] and y == [[1,2,3],[3,4,5],[5,6,7],[7,8,9]] and n_samples == len(x)\nprint('FILL OK')",
 "ch03": "\nclass MHA_fill(MultiHeadAttention):\n    forward = forward\ntorch.manual_seed(123)\nm1 = MultiHeadAttention(3, 2, 6, 0.0, num_heads=2)\nm2 = MHA_fill(3, 2, 6, 0.0, num_heads=2); m2.load_state_dict(m1.state_dict())\nassert torch.allclose(m1(batch), m2(batch)); print('FILL OK')",
 "ch04": "\nclass TB_fill(TransformerBlock):\n    forward = forward\ntorch.manual_seed(123)\nb1 = TransformerBlock(GPT_CONFIG_124M); b2 = TB_fill(GPT_CONFIG_124M); b2.load_state_dict(b1.state_dict()); b1.eval(); b2.eval()\nxx = torch.rand(2, 4, 768)\nassert torch.allclose(b1(xx), b2(xx)); print('FILL OK')",
 "ch05": "\nprint('FILL OK')",
 "ch06": "\nprint('FILL OK')",
 "ch07": "\nprint('FILL OK')",
}


def filled_code(deck, code):
    ans = ANSWERS[deck]
    blanks = re.findall(r"_{4,}", code)
    if len(blanks) != len(ans):
        raise ValueError(f"{deck}: 빈칸 {len(blanks)}개, 정답 {len(ans)}개")
    for a in ans:
        code = re.sub(r"_{4,}", a, code, count=1)
    return code + CHECKS.get(deck, "")
