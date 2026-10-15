"""CLI: `python -m app.generation.download` — fetch the generation model once (needs network).

Downloads one public, ungated GGUF file into the git-ignored `models/` cache (no token needed),
then loads it offline to confirm it runs. All later use is offline.
"""

import sys
import time

from app.config import get_settings
from app.generation.base import GenerationError
from app.generation.llamacpp import LlamaCppGenerator, download_model


def main() -> int:
    settings = get_settings()
    try:
        path = download_model(settings)
        started = time.perf_counter()
        generator = LlamaCppGenerator(settings)
        load_seconds = time.perf_counter() - started
    except GenerationError as exc:
        print(f"DOWNLOAD/LOAD FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"model:   {generator.model_id}")
    print(f"file:    {path}  (~{path.stat().st_size / 1e6:.0f} MB)")
    print(f"context: {generator.context_tokens} tokens; loaded offline in {load_seconds:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
