"""The engine protocol's calculations (serve/engine/protocol.py, serve/engine/slots.py): a run's GEN keys, where its
ids are, what the slots still cover of a prompt, and the slot a prompt takes."""
import unittest

from serve.engine.protocol import prompt_ref, run_keys, still_met
from serve.engine.slots import pick_slot, resumes


class RunTest(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(run_keys(" grammar=x", 40, True), " grammar=x gprompt=40")
        self.assertEqual(run_keys(" grammar=x", 40, False), " grammar=x")
        self.assertEqual(run_keys(" grammar=x gprompt=9", 40, True), " grammar=x gprompt=9")
        self.assertEqual(run_keys(" seed=1", 40, True), " seed=1")

    def test_ref(self):
        self.assertEqual(prompt_ref(7, []), "#7")
        self.assertEqual(prompt_ref(7, [3, 4]), "#7+3,4")

    def test_still_met(self):
        self.assertEqual(still_met([5, 6, 7], [1, 1, 2], [1, 2, 2]), [5, 0, 7])
        self.assertEqual(still_met([], [], [1, 2]), [])


class PickTest(unittest.TestCase):
    order = [0, 1, 2]

    def pick(self, busy, held, used, owner, meet, size=100, session=None):
        return pick_slot(self.order, busy, held, used, owner, meet, size, session)

    def test_none_free(self):
        self.assertIsNone(self.pick([True] * 3, [0] * 3, [0] * 3, {}, [0] * 3))

    def test_own_continued_slot_first(self):
        self.assertEqual(self.pick([False] * 3, [50, 0, 60], [0, 0, 0], {0: "a", 2: "b"}, [50, 0, 60], session="a"), 0)

    def test_unowned_longest_prefix_else_empty_then_oldest(self):
        self.assertEqual(self.pick([False] * 3, [10, 30, 0], [0, 0, 0], {}, [10, 30, 0]), 1)
        self.assertEqual(self.pick([False] * 3, [10, 0, 0], [0, 5.0, 2.0], {}, [0, 0, 0]), 2)

    def test_another_sessions_slot_last(self):
        self.assertEqual(self.pick([False, True, True], [9, 0, 0], [0, 0, 0], {0: "b"}, [0, 0, 0], session="a"), 0)

    def test_a_whole_prompt_is_no_prefix(self):
        self.assertFalse(resumes(0, [100], 100))
        self.assertTrue(resumes(0, [99], 100))
        self.assertFalse(resumes(0, [0], 100))


if __name__ == "__main__":
    unittest.main()
