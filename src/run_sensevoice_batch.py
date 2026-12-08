from __future__ import annotations

import multiprocessing

from sensevoice_batch.app import main


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
