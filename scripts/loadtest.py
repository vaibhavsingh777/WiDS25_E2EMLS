"""Closed-loop HTTP load test for the inference service.

    uv run python scripts/loadtest.py --url http://127.0.0.1:8000 --concurrency 32 --duration 30 \
        --images data/manifests/plantdoc_v2.csv --out runs/<dir>/loadtest.jsonl

`concurrency` virtual users each send a request, wait for the response, and repeat.
With `--rate`, schedule a fixed number of requests per second and use concurrency
as the in-flight cap. Count excess arrivals as client drops.
Prints and appends one JSON summary line: throughput, latency percentiles, error counts.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import time
from pathlib import Path

import httpx
import numpy as np


async def request(client: httpx.AsyncClient, url: str, body: bytes, started_at: float, lat: list, codes: dict) -> None:
    try:
        response = await client.post(f"{url}/v1/predict", files={"file": ("leaf.jpg", body, "image/jpeg")})
        code = response.status_code
    except httpx.HTTPError as error:
        code = type(error).__name__
    codes[code] = codes.get(code, 0) + 1
    if code == 200:
        lat.append((time.perf_counter() - started_at) * 1000)


async def user(
    client: httpx.AsyncClient,
    url: str,
    payloads: list[bytes],
    stop_at: float,
    lat: list,
    codes: dict,
    rng: random.Random,
) -> None:
    while time.perf_counter() < stop_at:
        body = rng.choice(payloads)
        await request(client, url, body, time.perf_counter(), lat, codes)


async def fixed_rate(client, args, payloads, start, lat, codes) -> None:
    rng = random.Random(0)
    outstanding = set()
    for index in range(round(args.rate * args.duration)):
        scheduled = start + index / args.rate
        await asyncio.sleep(max(0, scheduled - time.perf_counter()))
        body = rng.choice(payloads)
        if len(outstanding) >= args.concurrency:
            codes["client_drop"] = codes.get("client_drop", 0) + 1
            continue
        task = asyncio.create_task(request(client, args.url, body, scheduled, lat, codes))
        outstanding.add(task)
        task.add_done_callback(outstanding.discard)
    await asyncio.gather(*outstanding)


async def run(args) -> dict:
    with open(args.images, newline="") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(0)
    sample = rng.sample(rows, min(args.num_images, len(rows)))
    payloads = [(Path(args.raw_root) / r["path"]).read_bytes() for r in sample]
    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(timeout=30, limits=limits) as client:
        info = (await client.get(f"{args.url}/v1/model")).json()
        # warm-up
        await asyncio.gather(
            *[
                client.post(f"{args.url}/v1/predict", files={"file": ("w.jpg", p, "image/jpeg")})
                for p in payloads[: args.concurrency]
            ]
        )
        lat: list[float] = []
        codes: dict = {}
        t0 = time.perf_counter()
        stop_at = t0 + args.duration
        if args.rate:
            await fixed_rate(client, args, payloads, t0, lat, codes)
        else:
            await asyncio.gather(
                *[
                    user(client, args.url, payloads, stop_at, lat, codes, random.Random(i))
                    for i in range(args.concurrency)
                ]
            )
        elapsed = time.perf_counter() - t0
    a = np.array(lat) if lat else np.array([np.nan])
    result = {
        "label": args.label,
        "concurrency": args.concurrency,
        "duration_s": round(elapsed, 2),
        "variant": info.get("variant"),
        "max_batch": info.get("max_batch"),
        "ok": int(codes.get(200, 0)),
        "codes": {str(k): v for k, v in codes.items()},
        "throughput_rps": len(lat) / elapsed,
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "mean_ms": float(a.mean()),
    }
    if args.rate:
        result.update(offered_rps=args.rate, scheduled_requests=round(args.rate * args.duration))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--duration", type=float, default=30)
    ap.add_argument("--rate", type=float, default=0, help="fixed offered requests per second, 0 for closed-loop")
    ap.add_argument("--images", default="data/manifests/plantdoc_v2.csv")
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--num-images", type=int, default=200)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.concurrency < 1 or not np.isfinite(args.duration) or args.duration <= 0:
        ap.error("concurrency and duration must be positive and finite")
    if not np.isfinite(args.rate) or args.rate < 0 or (args.rate and round(args.rate * args.duration) < 1):
        ap.error("rate must be finite and nonnegative and schedule at least one request when enabled")
    res = asyncio.run(run(args))
    print(json.dumps(res))
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
