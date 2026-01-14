# Git Workflow

## Branch Strategy

- **Always work in your own feature branch**, never directly on `main`
- Create branches with descriptive names using these prefixes:
  - `feature/` - New functionality (e.g., `feature/tor-linus_uncertainty-quantification`)
  - `fix/` - Bug fixes (e.g., `fix/tor-linus_data-loader-bug`)
  - `experiment/` - Experimental approaches (e.g., `experiment/tor-linus_alternative-uq`)
  - `refactor/` - Code restructuring (e.g., `refactor/tor-linus_modularize-preprocessing`)
  - `docs/` - Documentation only (e.g., `docs/tor-linus_update-readme`)
  - `test/` - Adding tests (e.g., `test/tor-linus_unit-tests`)
  - `chore/` - Maintenance tasks (e.g., `chore/tor-linus_update-dependencies`)
  
  ```bash
  git checkout -b feature/surname-name_task-description
  ```
- Commit and push frequently to back up your work
- Coordinate with the team (contact: Timo) before merging to `main`

## Keeping Branches Updated

```bash
# Regularly sync with main to avoid conflicts
git checkout main
git pull origin main
git checkout feature/your-branch
git merge main
```

## ⚠️ Important: Data and Models

**Do NOT delete, move, or modify files in these directories:**
- `data/`
- `models/`
- `checkpoints/`
- `results/`
- `outputs/`
- `...`

**Why?** These directories are `.gitignore`d and **not tracked by Git**. Changes are **shared across all branches** and can break other people's work. If you need to modify data or models, coordinate with the team first.
