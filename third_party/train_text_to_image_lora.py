"""
Lightweight local shim for the LoRA baseline entrypoint.

The project uses `scripts/train_lora.py` as the maintained training wrapper.
This file exists so the repository layout mirrors the project plan and makes it
clear where an upstream Diffusers script could be vendored later if desired.
"""

from scripts.train_lora import main


if __name__ == "__main__":
    main()
