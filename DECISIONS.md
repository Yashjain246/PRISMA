# DECISIONS

Format: date | subtask | choice | reason.

| Date | Subtask | Choice | Reason |
| --- | --- | --- | --- |
| 2026-12-09 | 0.2 | Use Python 3.13.15 (installed system Python) instead of 3.11; `tensorflow-cpu>=2.20` | Only 3.13 is installed (`py -0`); TF 2.20 ships Windows CPU wheels for 3.13. Installing another Python would need user action. |
