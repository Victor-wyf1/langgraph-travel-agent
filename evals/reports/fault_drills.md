# Automated Fault-Injection & Concurrency Recovery Drills

- **Timestamp**: `2026-12-18T06:39:43.430376+08:00`
- **Pass Rate**: `4/4` (`all_assertions_passed: true`)

| Drill ID | Fault Injection & Concurrency Scenario | Status | Measured Latency | Reconciliation Evidence |
|---|---|---|---|---|
| `DRILL-01` | Lost supplier receipt (`pending`) + worker crash/restart + idempotent inquiry reconciliation | `PASS` | **`4.40 ms`** | `{"before_recovery_orders": {"ticket": "confirmed", "meal": "confirmed", "hotel": "pending"}, "after_recovery_status": "complete", "hotel_supplier_creates": 1, "hotel_supplier_inquires": 1, "three_way_counts": {"supplier_orders": 3, "local_confirmed": 3, "calendar_events": 3}}` |
| `DRILL-02` | Mid-plan party-size edit + delayed stale `v1` quote injection + stale `v1` confirm replay | `PASS` | **`63.03 ms`** | `{"active_version": 2, "stale_v1_quote_leaked": false, "old_v1_confirm_http_status": 409, "supplier_creates_from_stale_confirm": 0, "orders_created": 0, "rejected_audit_events": 1}` |
| `DRILL-03` | Confirmed booking with failed calendar sync + 2x idempotent transactional outbox replay | `PASS` | **`2.21 ms`** | `{"missing_calendar_before": 3, "after_first_replay_events": 3, "after_second_replay_events": 3, "missing_calendar_after": 0}` |
| `DRILL-04` | 8 concurrent sessions racing for the last 2 family rooms (`BEGIN IMMEDIATE` atomic lock) | `PASS` | **`49.09 ms`** | `{"http_status_distribution": [200, 200, 409, 409, 409, 409, 409, 409], "final_confirmed_rooms": 8, "room_stock_ceiling": 8, "oversold_rooms": 0, "calendar_events": 8}` |
