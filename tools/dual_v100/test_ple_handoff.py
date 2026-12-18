from itertools import permutations
import unittest

from tools.dual_v100.ple_handoff import Handoff


def sample(row, column):
    return (0x8000 | row, 0x3F80 + column)


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.h = Handoff(2, 8)

    def publish(self, slot=0):
        return self.h.publish(slot, (2, 1), 3, sample)

    def test_one_decode_per_live_position_both_ranks_exact_and_padding_positive_zero(self):
        calls = []
        def decode(row, column):
            calls.append((row, column))
            return sample(row, column)
        ticket = self.h.publish(0, (2, 1), 3, decode)
        expected = (0x8000, 0x3F80, 0x8000, 0x3F81, 0, 0, 0x8001, 0x3F80, 0, 0, 0, 0)
        self.assertEqual(self.h.acquire(ticket, 0), expected)
        self.assertEqual(self.h.acquire(ticket, 1), expected)
        self.assertEqual(calls, [(0, 0), (0, 1), (1, 0)])

    def test_all_six_valid_acquire_finish_interleavings(self):
        for order in permutations(((0, "acquire"), (0, "finish"), (1, "acquire"), (1, "finish"))):
            if any(order.index((r, "acquire")) > order.index((r, "finish")) for r in (0, 1)):
                continue
            with self.subTest(order=order):
                ticket = self.publish()
                for rank, operation in order:
                    with self.assertRaisesRegex(RuntimeError, "busy"):
                        self.publish()
                    getattr(self.h, operation)(ticket, rank)
                retry = self.publish()
                self.assertEqual(retry.generation, ticket.generation + 1)
                with self.assertRaisesRegex(RuntimeError, "stale"):
                    self.h.finish(ticket, 0)
                self.h.cancel(retry)

    def test_cancel_does_not_revoke_acquired_read(self):
        ticket = self.publish()
        words = self.h.acquire(ticket, 1)
        self.h.cancel(ticket)
        with self.assertRaisesRegex(RuntimeError, "not eligible"):
            self.h.acquire(ticket, 0)
        with self.assertRaisesRegex(RuntimeError, "busy"):
            self.publish()
        self.h.finish(ticket, 1)
        self.assertEqual(words[:2], sample(0, 0))
        second = self.publish()
        self.h.cancel(second)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.h.acquire(second, 1)

    def test_slots_independent_and_reject_duplicate_or_unowned_finishes(self):
        a, b = self.publish(0), self.publish(1)
        self.assertEqual(a.generation, b.generation)
        with self.assertRaisesRegex(RuntimeError, "does not own"):
            self.h.finish(a, 0)
        self.h.acquire(a, 0)
        with self.assertRaisesRegex(RuntimeError, "not eligible"):
            self.h.acquire(a, 0)
        self.h.finish(a, 0)
        with self.assertRaisesRegex(RuntimeError, "does not own"):
            self.h.finish(a, 0)
        with self.assertRaisesRegex(ValueError, "invalid rank"):
            self.h.acquire(b, 2)
        self.h.cancel(b)
        self.publish(1)
        with self.assertRaisesRegex(RuntimeError, "busy"):
            self.publish(0)

    def test_bad_geometry_and_decoder_failure_leave_slot_unpublished(self):
        for lengths, columns in [((5,), 4), ((2, 1), 5), ((0,), 3), ((), 3)]:
            with self.subTest(lengths=lengths, columns=columns), self.assertRaises(ValueError):
                self.h.publish(0, lengths, columns, sample)
        with self.assertRaisesRegex(ValueError, "BF16"):
            self.h.publish(0, (2,), 2, lambda r, c: (0, -1) if c else sample(r, c))
        self.assertEqual(self.publish().generation, 1)


if __name__ == "__main__":
    unittest.main()
