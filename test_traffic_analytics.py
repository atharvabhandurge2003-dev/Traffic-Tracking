import unittest

from traffic_analytics import Track, TrafficAnalytics, congestion, flow_by_minute


def observed(x, y, track_id=7, vehicle="car", inside=True):
    return [(Track(track_id, vehicle, 0.9, (x - 3, y - 5, x + 3, y)), inside)]


class TrafficAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.analytics = TrafficAnalytics(((20, 100), (200, 100)), band=5, max_gap=0.5)

    def test_counts_once_and_interpolates_event_time(self):
        self.analytics.update(observed(50, 80), 0)
        self.analytics.update(observed(50, 102), 0.1)
        event, = self.analytics.update(observed(50, 120), 0.2).events
        self.assertEqual(event.direction, "negative to positive")
        self.assertAlmostEqual(event.timestamp_s, 0.1)
        self.assertEqual(self.analytics.update(observed(50, 80), 0.3).events, [])
        self.assertEqual(sum(self.analytics.totals.values()), 1)

    def test_oblique_line_direction_and_class_vote(self):
        analytics = TrafficAnalytics(((20, 20), (100, 100)), band=3, max_gap=0.5)
        analytics.update(observed(50, 70, vehicle="truck"), 0)
        analytics.update(observed(50, 65, vehicle="truck"), 0.1)
        event, = analytics.update(observed(50, 30), 0.2).events
        self.assertEqual((event.vehicle, event.direction), ("truck", "positive to negative"))

    def test_ignores_finite_segment_extension(self):
        self.analytics.update(observed(300, 80), 0)
        self.assertEqual(self.analytics.update(observed(300, 120), 0.1).events, [])

    def test_requires_initial_stable_side(self):
        for index, y in enumerate([102, 98, 120]):
            self.assertEqual(self.analytics.update(observed(50, y), index / 10).events, [])

    def test_gap_and_roi_exit_clear_crossing_state(self):
        self.analytics.update(observed(50, 80), 0)
        self.assertEqual(self.analytics.update(observed(50, 120), 0.6).events, [])
        self.assertEqual(self.analytics.update(observed(50, 100, inside=False), 0.7).occupancy, 0)
        self.assertEqual(self.analytics.update(observed(50, 80), 0.8).events, [])

    def test_occupancy_and_motion(self):
        self.analytics.update(observed(50, 50), 0)
        stats = self.analytics.update(observed(60, 50) + observed(100, 200, track_id=8, inside=False), 0.25)
        self.assertEqual((stats.occupancy, stats.mean_motion, stats.congestion), (1, 40, "Light"))
        self.assertEqual(congestion(15, None), "Unknown")
        self.assertEqual(congestion(15, 50), "Heavy")
        self.assertEqual(congestion(15, 80), "Moderate")

    def test_flow_has_empty_bins_and_partial_final_minute(self):
        rows = flow_by_minute([30, 120, 130], 135)
        self.assertEqual([row["crossings"] for row in rows], [1, 0, 2])
        self.assertEqual([row["vehicles_per_minute"] for row in rows], [1, 0, 8])


if __name__ == "__main__":
    unittest.main()
