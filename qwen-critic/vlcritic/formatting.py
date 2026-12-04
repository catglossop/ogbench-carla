from __future__ import annotations


def candidate_action_text(action: list[float]) -> str:
    pairs = [action[i : i + 4] for i in range(0, len(action), 4)]
    return "; ".join(
        f"t+{i + 1}: dx={p[2]:+.3f}m, dy={p[3]:+.3f}m" for i, p in enumerate(pairs)
    )
