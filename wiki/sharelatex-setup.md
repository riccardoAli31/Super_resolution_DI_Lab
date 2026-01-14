# ShareLaTeX Report Submodule Setup

The project report is maintained in ShareLaTeX and included as a git submodule in the `report/` directory.

## Avoiding Repeated Authentication

To avoid entering your auth token every time you pull/push to the `report/` submodule:

```bash
cd /p/project1/hai_1121/workspace_[yourname]/report
git config --local credential.helper store
git pull  # Enter credentials from ShareLatex once, they'll be stored
```

This stores your credentials locally for the report submodule only.

## Working with the Report

1. **Pull latest changes:**
   ```bash
   cd /p/project1/hai_1121/workspace_[yourname]/report
   git pull
   ```

2. **Push your changes:**
   ```bash
   cd /p/project1/hai_1121/workspace_[yourname]/report
   git add .
   git commit -m "Update report section"
   git push
   ```

## Important Notes

- The report submodule is a separate git repository
- Changes to the report must be committed and pushed separately from the main repository
- Always pull before making changes to avoid conflicts
