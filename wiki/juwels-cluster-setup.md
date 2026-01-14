# Working on JUWELS Cluster

> ## 🚨 CRITICAL: Read-Only Shared Directory 🚨
> 
> **`/p/project1/hai_1121/new_folder` is READ-ONLY for everyone!**
> 
> - Contains shared data and resources
> - **DO NOT modify anything** in this directory without team coordination
> - Work only in your personal `workspace_[yourname]` directory

## Initial Setup (One-time per user)

### 1. Set Umask for Group-Writable Files
```bash
echo 'umask 002' >> ~/.bashrc
source ~/.bashrc
```

### 2. Configure SSH for GitHub
```bash
# Generate SSH key with passphrase
ssh-keygen -t ed25519 -C "your_username@juwels"

# Show your public key (copy this)
cat ~/.ssh/id_ed25519.pub

# Configure SSH to use port 443 (port 22 is blocked)
cat > ~/.ssh/config << 'EOF'
Host github.com
    Hostname ssh.github.com
    Port 443
    User git
EOF
chmod 600 ~/.ssh/config

# Test connection
ssh -T git@github.com
```

### 3. Add SSH Key to GitHub
- Go to https://github.com/settings/keys
- Click "New SSH key"
- Title: `JUWELS Cluster`
- Paste your public key from step 2
- Click "Add SSH key"

### 4. Create Your Personal Workspace

Each team member should create their own clone of the repository.

**Replace `[yourname]` with your actual name** (e.g., `workspace_timo`, `workspace_ming`, etc.)

```bash
cd /p/project1/hai_1121
git clone git@github.com:Dr1zz3l/TUM_DI_Lab_DLR.git workspace_[yourname]
cd workspace_[yourname]
git checkout [yourname]  # Switch to your personal branch
```

### 5. Fix Git Permissions in Your Workspace
```bash
cd /p/project1/hai_1121/workspace_[yourname]
find .git -user $USER -exec chmod g+w {} +
```

### Why These Steps?
- **Personal Workspaces**: Each team member works in their own clone to avoid conflicts
- **Permissions**: Files need to be group-writable for backup and maintenance purposes
- **Umask**: Ensures new files you create are automatically group-writable
- **SSH**: GitHub access from the cluster requires SSH over port 443

## Next Steps

After completing this setup, see:
- **[Daily Workflow Guide](daily-workflow.md)** - How to work on the cluster day-to-day
- **[ShareLaTeX Setup](sharelatex-setup.md)** - Configure the report submodule
