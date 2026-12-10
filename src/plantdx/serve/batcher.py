"""Async dynamic batcher: many concurrent requests -> one model call.

Producer/consumer over a bounded asyncio.Queue. The consumer takes the first waiting
item, then keeps collecting until `max_batch` items or `max_wait_ms` has elapsed since
that first item, and runs inference for the whole batch in a worker thread so the
event loop keeps accepting requests. A full queue rejects immediately (load shedding)
instead of letting latency grow without bound.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np


class QueueFull(RuntimeError):
    pass


@dataclass
class _Item:
    x: np.ndarray
    fut: asyncio.Future
    t_enqueue: float


class DynamicBatcher:
    def __init__(
        self,
        infer: Callable[[np.ndarray], np.ndarray],
        max_batch: int = 32,
        max_wait_ms: float = 5.0,
        max_queue: int = 512,
        on_batch: Callable[[int, float, float], None] | None = None,
    ):
        self.infer = infer
        self.max_batch = max_batch
        self.max_wait = max_wait_ms / 1000
        self.queue: asyncio.Queue[_Item] = asyncio.Queue(maxsize=max_queue)
        self.on_batch = on_batch
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")
        self._task: asyncio.Task | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop(), name="dynamic-batcher")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._executor.shutdown(wait=True)

    async def submit(self, x: np.ndarray) -> np.ndarray:
        fut = asyncio.get_running_loop().create_future()
        try:
            self.queue.put_nowait(_Item(x, fut, time.perf_counter()))
        except asyncio.QueueFull as e:
            raise QueueFull("inference queue is full") from e
        return await fut

    async def _collect(self) -> list[_Item]:
        first = await self.queue.get()
        batch = [first]
        deadline = time.perf_counter() + self.max_wait
        while len(batch) < self.max_batch:
            # drain whatever is already queued without waiting
            while len(batch) < self.max_batch and not self.queue.empty():
                batch.append(self.queue.get_nowait())
            remaining = deadline - time.perf_counter()
            if len(batch) >= self.max_batch or remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self.queue.get(), remaining))
            except TimeoutError:
                break
        return batch

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = await self._collect()
            batch = [it for it in batch if not it.fut.cancelled()]  # client went away
            if not batch:
                continue
            t0 = time.perf_counter()
            queue_wait = t0 - min(it.t_enqueue for it in batch)
            try:
                out = await loop.run_in_executor(self._executor, self.infer, np.stack([it.x for it in batch]))
            except Exception as e:  # fail every request in the batch, keep serving
                for it in batch:
                    if not it.fut.done():
                        it.fut.set_exception(e)
                continue
            for i, it in enumerate(batch):
                if not it.fut.done():
                    it.fut.set_result(out[i])
            if self.on_batch:
                self.on_batch(len(batch), time.perf_counter() - t0, queue_wait)
