from __future__ import annotations

import argparse
import csv
import heapq
import json
import random
import statistics
import time
import tracemalloc
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable


@dataclass(slots=True)
class Product:
    product_id: int
    category: str
    price: float
    stock: int
    popularity: float


class BaselineStore:
    """Phase 2-style PoC: list scans and full sorting."""

    def __init__(self, products: Iterable[Product]):
        self.products = list(products)

    def get_product(self, product_id: int) -> Product | None:
        for product in self.products:
            if product.product_id == product_id:
                return product
        return None

    def update_stock(self, product_id: int, delta: int) -> bool:
        product = self.get_product(product_id)
        if product is None or product.stock + delta < 0:
            return False
        product.stock += delta
        return True

    def recommend(self, category: str, k: int = 10) -> list[Product]:
        candidates = [p for p in self.products if p.category == category and p.stock > 0]
        candidates.sort(key=lambda p: (p.popularity, -p.price), reverse=True)
        return candidates[:k]


class LRUCache:
    def __init__(self, capacity: int = 256):
        self.capacity = capacity
        self._items: OrderedDict[tuple[str, int], list[int]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[str, int]) -> list[int] | None:
        if key not in self._items:
            self.misses += 1
            return None
        self._items.move_to_end(key)
        self.hits += 1
        return list(self._items[key])

    def put(self, key: tuple[str, int], value: list[int]) -> None:
        self._items[key] = list(value)
        self._items.move_to_end(key)
        if len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def invalidate_category(self, category: str) -> None:
        for key in [key for key in self._items if key[0] == category]:
            del self._items[key]


class OptimizedStore:
    """Hash-indexed inventory, category index, bounded LRU caching, and top-k selection."""

    def __init__(self, products: Iterable[Product], cache_capacity: int = 256):
        self.by_id: dict[int, Product] = {}
        self.by_category: dict[str, set[int]] = defaultdict(set)
        self.cache = LRUCache(cache_capacity)
        for product in products:
            self.by_id[product.product_id] = product
            self.by_category[product.category].add(product.product_id)

    def get_product(self, product_id: int) -> Product | None:
        return self.by_id.get(product_id)

    def update_stock(self, product_id: int, delta: int) -> bool:
        product = self.by_id.get(product_id)
        if product is None or product.stock + delta < 0:
            return False
        product.stock += delta
        self.cache.invalidate_category(product.category)
        return True

    def recommend(self, category: str, k: int = 10) -> list[Product]:
        key = (category, k)
        cached_ids = self.cache.get(key)
        if cached_ids is not None:
            return [self.by_id[pid] for pid in cached_ids]
        candidates = (self.by_id[pid] for pid in self.by_category.get(category, ()))
        available = (p for p in candidates if p.stock > 0)
        top = heapq.nlargest(k, available, key=lambda p: (p.popularity, -p.price))
        self.cache.put(key, [p.product_id for p in top])
        return top


def generate_products(n: int, seed: int = 532) -> list[Product]:
    rng = random.Random(seed)
    categories = ["electronics", "books", "home", "sports", "fashion", "toys", "grocery", "office"]
    return [
        Product(
            product_id=i,
            category=categories[i % len(categories)],
            price=round(rng.uniform(5, 1500), 2),
            stock=rng.randint(0, 500),
            popularity=rng.random() * 100,
        )
        for i in range(n)
    ]


def clone_products(products: list[Product]) -> list[Product]:
    return [Product(**asdict(p)) for p in products]


def timed(operation, repeats: int = 5) -> float:
    values = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        operation()
        values.append((time.perf_counter_ns() - start) / 1_000_000)
    return statistics.median(values)


def peak_memory_mb(factory) -> float:
    tracemalloc.start()
    obj = factory()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del obj
    return peak / (1024 * 1024)


def benchmark(sizes: list[int], output_dir: Path) -> list[dict[str, float | int]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in sizes:
        products = generate_products(n)
        baseline = BaselineStore(clone_products(products))
        optimized = OptimizedStore(clone_products(products))
        target = n - 1
        category = "electronics"

        # Warm the optimized recommendation cache, then measure repeated-query behavior.
        optimized.recommend(category, 10)
        row = {
            "dataset_size": n,
            "baseline_lookup_ms": timed(lambda: baseline.get_product(target), 11),
            "optimized_lookup_ms": timed(lambda: optimized.get_product(target), 11),
            "baseline_recommend_ms": timed(lambda: baseline.recommend(category, 10), 7),
            "optimized_recommend_cached_ms": timed(lambda: optimized.recommend(category, 10), 7),
            "baseline_build_peak_mb": peak_memory_mb(lambda: BaselineStore(clone_products(products))),
            "optimized_build_peak_mb": peak_memory_mb(lambda: OptimizedStore(clone_products(products))),
        }
        row["lookup_speedup"] = row["baseline_lookup_ms"] / max(row["optimized_lookup_ms"], 1e-9)
        row["recommend_speedup"] = row["baseline_recommend_ms"] / max(row["optimized_recommend_cached_ms"], 1e-9)
        rows.append(row)
        print(json.dumps(row, indent=2))

    csv_path = output_dir / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "benchmark_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def stress_test(n: int = 200_000, operations: int = 50_000) -> dict[str, float | int]:
    products = generate_products(n, seed=999)
    store = OptimizedStore(products, cache_capacity=64)
    rng = random.Random(1001)
    start = time.perf_counter()
    successes = 0
    for i in range(operations):
        if i % 5 == 0:
            successes += bool(store.recommend("electronics", 10))
        else:
            successes += store.get_product(rng.randrange(n)) is not None
    elapsed = time.perf_counter() - start
    result = {
        "products": n,
        "operations": operations,
        "successful_operations": successes,
        "elapsed_seconds": round(elapsed, 4),
        "operations_per_second": round(operations / elapsed, 2),
        "cache_hits": store.cache.hits,
        "cache_misses": store.cache.misses,
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 optimization benchmark")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--output", default="results")
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000, 10000, 50000, 100000])
    args = parser.parse_args()
    output_dir = Path(args.output)
    if args.benchmark:
        benchmark(args.sizes, output_dir)
    if args.stress:
        output_dir.mkdir(parents=True, exist_ok=True)
        result = stress_test()
        (output_dir / "stress_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not args.benchmark and not args.stress:
        parser.print_help()


if __name__ == "__main__":
    main()
