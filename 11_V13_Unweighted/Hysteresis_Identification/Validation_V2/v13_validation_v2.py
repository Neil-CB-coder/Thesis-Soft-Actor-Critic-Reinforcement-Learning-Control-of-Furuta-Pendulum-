"""One-time reserved V2 hardware validation runner for the frozen V13 model."""

from __future__ import annotations

import builtins

import v13_hysteresis_identification as collector


collector.PROFILES = {
    "validation_v2_reserved": {
        "powered": True,
        "duration_s": 6.5,
        "preflight": "down",
        "description": (
            "Reserved V2 mixed-pulse validation for frozen candidate "
            "memory_fit_20261115_143432. Run once only."
        ),
        "segments": [
            [0.75, 0.93, 85],
            [1.60, 1.75, -95],
            [2.55, 2.80, 65],
            [3.65, 3.85, -60],
        ],
    }
}


def validation_input(prompt: str = "") -> str:
    if "RUN V13 IDENTIFICATION" not in prompt:
        return ORIGINAL_INPUT(prompt)
    answer = ORIGINAL_INPUT("Type RUN V13 VALIDATION V2 to arm the motor: ").strip()
    if answer == "RUN V13 VALIDATION V2":
        return "RUN V13 IDENTIFICATION"
    return answer


ORIGINAL_INPUT = builtins.input


def main() -> None:
    builtins.input = validation_input
    try:
        collector.main()
    finally:
        builtins.input = ORIGINAL_INPUT


if __name__ == "__main__":
    main()
