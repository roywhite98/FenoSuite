"""Bounded image decoding for the Qt views. Workers never touch widgets or QPixmap."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Event, Lock

import numpy as np
from PyQt6.QtCore import QObject, Qt, pyqtSignal

from plant_phenotype.datasets import mask_io


class ImageQueue(QObject):
    """Two workers, one current request and a cancellable, serial read-ahead."""

    ready = pyqtSignal(object)
    failed = pyqtSignal(str)
    _finished = pyqtSignal(object)

    def __init__(self, parent):
        super().__init__(parent)
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="image-io")
        self._current = None
        self._warm = None
        self._closed = False
        self._stop = Event()
        self._finished.connect(self._deliver, Qt.ConnectionType.QueuedConnection)
        parent.destroyed.connect(self.shutdown)

    def cancel(self):
        self._stop.set()
        for job in (self._current, self._warm):
            if job is not None:
                job.cancel()
        self._current = self._warm = None

    def request(self, func, *args):
        if self._closed:
            return
        self.cancel()
        self._current = self._pool.submit(func, *args)
        self._current.add_done_callback(self._post)

    def _post(self, job):
        if job.cancelled() or job is not self._current:
            return
        try:
            self._finished.emit(job)
        except RuntimeError:  # The owning tab was destroyed during decoding.
            pass

    def _deliver(self, job):
        if job is not self._current:
            return
        self._current = None
        try:
            result = job.result()
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.ready.emit(result)

    def prefetch(self, func, items):
        if self._closed:
            return
        self._stop.set()
        stop = self._stop = Event()

        def warm():
            for item in items:
                if stop.is_set():
                    break
                try:
                    func(item)
                except Exception:
                    # An unreadable neighbour must not block the selected image.
                    continue
        self._warm = self._pool.submit(warm)

    def shutdown(self, *, wait=False):
        self._closed = True
        self.cancel()
        self._pool.shutdown(wait=wait, cancel_futures=True)

    def wait(self):
        self.shutdown(wait=True)


def file_key(path: Path):
    stat = path.stat()
    return path, stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_ctime_ns


@lru_cache(maxsize=512)
def image_size(key):
    return mask_io.read_image_size(key[0])


class ImageCache:
    """Byte-limited LRU. A foreground read may join a prefetch of the same pixels."""

    def __init__(self, limit: int):
        self.limit = limit
        self.used = 0
        self._lock = Lock()
        self._images = OrderedDict()
        self._reading = {}

    def read(self, key, decode):
        with self._lock:
            if key in self._images:
                self._images.move_to_end(key)
                return self._images[key]
            pending = self._reading.get(key)
            if pending is None:
                self._reading[key] = job = Future()
        if pending is not None:
            return pending.result()
        try:
            image = decode()
            if image is not None and 0 < image.nbytes <= self.limit:
                image.setflags(write=False)
                with self._lock:
                    while self.used + image.nbytes > self.limit or len(self._images) >= 256:
                        self.used -= self._images.popitem(last=False)[1].nbytes
                    self._images[key] = image
                    self.used += image.nbytes
            job.set_result(image)
            return image
        except BaseException as exc:
            job.set_exception(exc)
            raise
        finally:
            with self._lock:
                del self._reading[key]

    def rgb(self, path: Path):
        return self.read(file_key(path), lambda: mask_io.load_rgb(path, readonly=True))

    def mask(self, ds, sample):
        if sample.mask:
            path = ds.abs(sample.mask)
            if not path.is_file():
                return None
            return self.read(("mask", file_key(path)), lambda: mask_io.read_label_mask(path))
        if sample.instances:
            return ds.load_index_mask(sample)
        return None
