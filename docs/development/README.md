# Development records

For maintainers. Nothing here is needed to use CELLSTINE.

- [Architecture](architecture.md)
- [Roadmap](ROADMAP.md)
- [Release checklist](release.md) and [package publication plan](publication-plan.md)
- [Message for sharing the code](sharing-message.md)
- [Function review](optimization/README.md): a ledger of every function as
  reviewed at commit `37d2137` (November 2026), with the
  [known limitations](optimization/release-preparation-audit.md) that review kept.
  The ledger is a record of that commit and is not updated for later edits.
  `python tools/review_inventory.py` refreshes it if a new review starts.
- [Working plans](superpowers/plans) behind that review
- Older records: [codebase inventory](codebase-inventory.md),
  [migration timeline](aristotle-migration-timeline.md),
  [October 2026 release preparation](release-preparation-2026-10-30.md),
  [CI permissions](security-workflow-permissions.md)

These files describe the repository as it was when they were written, so some
paths in them have since changed.
