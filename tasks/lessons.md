# Lessons Learned

<!-- Format: [date] | what went wrong | rule to prevent it -->
- [2026-04-05] | Skipped real e2e validation of Phase 1, only did syntax checks | Never mark a phase complete without running actual services. If a dependency (Docker, etc.) is missing, stop and tell the user — don't substitute with fake validation.
- [2026-04-05] | Defaulted to O(n^2) label computation when O(n) is straightforward | Always prefer efficient algorithms. Use sorted data + two-pointer/binary search for window operations. Weigh complexity against elegance — if O(n) isn't much harder, always choose it.
