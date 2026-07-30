import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phase3_optimization import BaselineStore, OptimizedStore, Product


class Phase3Tests(unittest.TestCase):
    def setUp(self):
        self.products = [
            Product(1, "books", 20.0, 5, 80.0),
            Product(2, "books", 15.0, 0, 99.0),
            Product(3, "books", 30.0, 2, 70.0),
            Product(4, "toys", 25.0, 7, 90.0),
        ]

    def test_lookup_existing_and_missing(self):
        store = OptimizedStore(self.products)
        self.assertEqual(store.get_product(1).category, "books")
        self.assertIsNone(store.get_product(999))

    def test_recommend_excludes_out_of_stock(self):
        store = OptimizedStore(self.products)
        ids = [p.product_id for p in store.recommend("books", 10)]
        self.assertEqual(ids, [1, 3])

    def test_negative_inventory_rejected(self):
        store = OptimizedStore(self.products)
        self.assertFalse(store.update_stock(3, -3))
        self.assertEqual(store.get_product(3).stock, 2)

    def test_cache_hit_and_invalidation(self):
        store = OptimizedStore(self.products)
        store.recommend("books", 2)
        store.recommend("books", 2)
        self.assertEqual(store.cache.hits, 1)
        store.update_stock(1, -5)
        self.assertEqual([p.product_id for p in store.recommend("books", 2)], [3])

    def test_baseline_and_optimized_same_result(self):
        baseline = BaselineStore([Product(p.product_id, p.category, p.price, p.stock, p.popularity) for p in self.products])
        optimized = OptimizedStore([Product(p.product_id, p.category, p.price, p.stock, p.popularity) for p in self.products])
        self.assertEqual(
            [p.product_id for p in baseline.recommend("books", 2)],
            [p.product_id for p in optimized.recommend("books", 2)],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
