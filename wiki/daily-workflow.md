# Daily Workflow on JUWELS Cluster


```bash
cd /p/project1/hai_1121/workspace_[yourname]
git pull                          # Get latest code 
                                  # ... make changes, run experiments ...
git add results/ logs/ code/      # Add your changes
git commit -m "Add experiment results" # Save changes with meaningful description
git push                          # Push back to GitHub
```


## Best Practices

- ✅ Commit frequently with clear messages
- ✅ Pull before starting work each day
- ✅ Push at the end of your work session
- ✅ Use descriptive branch names for experiments
- ❌ Don't commit large data files (use `.gitignore`)
- ❌ Don't modify `/p/project1/hai_1121/new_folder`