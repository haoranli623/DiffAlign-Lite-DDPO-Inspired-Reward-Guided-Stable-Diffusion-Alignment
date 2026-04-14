from __future__ import annotations


def not_implemented_v2_message() -> str:
    return (
        "DDPO-inspired v2 is intentionally scaffolded only. "
        "Implement cached denoising-transition log-probs and clipped "
        "importance-ratio updates only after v1 is stable."
    )
