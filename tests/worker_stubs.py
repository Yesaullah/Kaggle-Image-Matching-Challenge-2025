"""Stub extractors that kill their worker process, plus synthetic image folders (importable under spawn)."""
import os
import time
from pathlib import Path

from imc.workers import StubExtractor


class CrashStub(StubExtractor):
    """os._exit() when the image's pixel hash equals crash_key; mode 'once' (marker file) or 'always'."""

    def __init__(self, crash_key: str = "", marker: str = "", mode: str = "once", **kw):
        super().__init__(**kw)
        self.crash_key, self.marker, self.mode = crash_key, marker, mode

    def __call__(self, rgb):
        if self.crash_key and self.image_key(rgb) == self.crash_key:
            if self.mode == "always" or not Path(self.marker).exists():
                if self.marker:
                    Path(self.marker).write_text("x")
                os._exit(13)
        return super().__call__(rgb)


class HangStub(StubExtractor):
    """Sleeps forever on the image whose pixel hash equals hang_key (a hung, not dead, worker)."""

    def __init__(self, hang_key: str = "", **kw):
        super().__init__(**kw)
        self.hang_key = hang_key

    def __call__(self, rgb):
        if self.hang_key and self.image_key(rgb) == self.hang_key:
            while True:
                time.sleep(0.2)
        return super().__call__(rgb)


class StubbornHangStub(HangStub):
    """Like HangStub, but ignores SIGTERM (POSIX only): shutdown_now must escalate to kill()."""

    def __init__(self, **kw):
        import signal
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        super().__init__(**kw)


def make_images(d, n: int, size=(64, 48), seed: int = 0):
    """Write n distinct random PNGs of (w, h) size into d; return the sorted names."""
    import cv2
    import numpy as np

    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    names = [f"img{k:03d}.png" for k in range(n)]
    for nm in names:
        cv2.imwrite(str(d / nm), rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))
    return names


def make_spec(root, dataset: str, n: int, size=(64, 48), seed: int = 0):
    from imc.folders import FolderSpec, image_size

    d = Path(root) / dataset
    names = make_images(d, n, size, seed)
    return FolderSpec(dataset, d, names, {nm: image_size(d / nm) for nm in names})


from imc.matching import StubBackend  # noqa: E402


class CrashBackend(StubBackend):
    """os._exit() on the pair whose first keypoint-array rows hash to a marker (first call only in 'once' mode)."""

    def __init__(self, crash_pair=(0, 1), marker: str = "", mode: str = "once", **kw):
        super().__init__(**kw)
        self.crash_pair, self.marker, self.mode = tuple(crash_pair), marker, mode
        self._ids = {}

    def load(self, folder, i, n_cheap):
        kp = super().load(folder, i, n_cheap)
        self._ids[kp.tobytes()[:64]] = i
        return kp

    def match(self, f0, f1):
        a, b = self._ids.get(f0.tobytes()[:64]), self._ids.get(f1.tobytes()[:64])
        if (a, b) == self.crash_pair and (self.mode == "always" or not Path(self.marker).exists()):
            if self.marker:
                Path(self.marker).write_text("x")
            os._exit(13)
        return super().match(f0, f1)


def make_crash_engine(backend="stub", n_cheap=4096, tag="main", feat_cache=48, **kw):
    from imc.matching import PairEngine
    return PairEngine(CrashBackend(**kw), n_cheap, tag, feat_cache)
