# Contributing

---

### Reminder

*PR* - Pull Request

---

## Branches
- `main`: stable. Changes only by a pull request from `develop` before the presentation of Milestone 2, then tag `milestone-2`. NOBODY PUSHES TO `main`.
- `develop`: integration branch. Every change arrives by pull request with 1 review.
- `develop_{initials}` or `initials`: your work branch, created from `develop`. Initials: `WH`, `AU`, `OA`, `MS`, `MR`.

```bash
git switch develop && git pull
git switch -c develop_{initials}
# small commits, message starts with the task id: "T2: stream and filter arXiv json"
git push -u origin develop_{initials}   # then open a PR into develop
```

## Rules
- Pull from `develop` to `develop_{initials}` regularly. Keep PRs small.
- One owner per notebook file, so notebooks never conflict.
- Seed 42 everywhere. Every experiment run is logged through `src/tracking.py` (params, metrics, split name, seed, git hash).
- Never commit `data/raw/`, `data/interim/`, `data/processed/` or `models/`. Allowed in git: `data/sample/` (5k real abstracts) and the split id list.

## Reviews
- PR authors: pull requests to `develop` reviewed by Wojtek, Arek or Oliwier. Write on chat if you need merge accepted.

## Deadline
- [x] Gate 1, Sunday 29.11: Week 6 package on `develop` (data README, EDA, split, baseline, tracking).
- [x] Gate 2, Tuesday 1.12: Milestone 2 content, then feature freeze.
- [x] Wednesday 2.12: merge `develop` into `main`, tag `milestone-2`, rehearse.
- [ ] Gate 3: results frozen and deck drafted (final comparison table, interpretability and error analysis, thesis papers classified).
- [ ] Gate 4: freeze (`05_final_report.ipynb` runs top to bottom, README current, slides final and exported as PDF, demo works from a clean clone), then no new features.
- [ ] Final merge: merge `develop` into `main` by pull request, tag `final`, and submit all materials 48 hours before the presentation.