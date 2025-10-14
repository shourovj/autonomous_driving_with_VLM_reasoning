from typing import Dict, List, Tuple


CONSERVATIVE_ACTIONS = {
    "Slow down",
    "Slow down rapidly",
    "Go straight slowly",
    "Stop",
    "Wait",
}


def action_sequence_score(ref: List[str], pred: List[str]) -> float:
    """Dynamic programming alignment per DriveVLM supplementary.

    - Reward s_matching = 1.0 for exact token match
    - Penalties p_missing/p_redundant = 0.5 if conservative, else 1.0
    - Score normalized by len(ref)
    """
    n = len(ref)
    m = len(pred)
    if n == 0:
        return 0.0

    dp = [[0.0 for _ in range(m + 1)] for _ in range(n + 1)]

    for i in range(1, n + 1):
        token = ref[i - 1]
        penalty = 0.5 if token in CONSERVATIVE_ACTIONS else 1.0
        dp[i][0] = dp[i - 1][0] - penalty

    for j in range(1, m + 1):
        token = pred[j - 1]
        penalty = 0.5 if token in CONSERVATIVE_ACTIONS else 1.0
        dp[0][j] = dp[0][j - 1] - penalty

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            ref_tok = ref[i - 1]
            pred_tok = pred[j - 1]

            p_miss = 0.5 if ref_tok in CONSERVATIVE_ACTIONS else 1.0
            p_red = 0.5 if pred_tok in CONSERVATIVE_ACTIONS else 1.0

            s_missing = dp[i - 1][j] - p_miss
            s_redundant = dp[i][j - 1] - p_red

            if ref_tok == pred_tok:
                s_matching = dp[i - 1][j - 1] + 1.0
            else:
                s_matching = float('-inf')

            dp[i][j] = max(s_missing, s_redundant, s_matching)

    return dp[n][m] / max(1, n)





