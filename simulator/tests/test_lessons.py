import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "rl"))
from lessons import LESSONS, WINDOW, Course, score  # noqa: E402


class Rng(random.Random):
    integers = random.Random.randrange


class LessonTest(unittest.TestCase):
    def test_needs_a_full_window_to_pass(self):
        course = Course()
        self.assertFalse(any(course.record(0, 1.0) for _ in range(WINDOW - 1)))
        self.assertTrue(course.record(0, 1.0))
        self.assertEqual((course.at, len(course.recent)), (1, 0))

    def test_failing_or_review_rounds_do_not_advance(self):
        course = Course(2)
        for _ in range(3 * WINDOW):
            self.assertFalse(course.record(0, 1.0))
            self.assertFalse(course.record(2, 0.5))
        self.assertEqual(course.at, 2)

    def test_last_lesson_stays(self):
        course = Course(len(LESSONS) - 1)
        self.assertFalse(any(course.record(course.at, 1.0) for _ in range(WINDOW * 2)))

    def test_reviews_only_earlier_lessons(self):
        rng, course = Rng(0), Course(3)
        seen = [course.pick(rng) for _ in range(400)]
        self.assertEqual(set(seen), {0, 1, 2, 3})
        self.assertGreater(seen.count(3), 250)

    def test_scores(self):
        turn = next(x for x in LESSONS if x.spread[0] >= 90)
        self.assertEqual(score(turn, False, [1.0, None], 0, 0), 0.5)
        self.assertEqual(score(LESSONS[0], True, [None, None], 0, 0), 1.0)


if __name__ == "__main__":
    unittest.main()
