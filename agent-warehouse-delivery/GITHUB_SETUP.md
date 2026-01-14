# How to Push to GitHub

## Prerequisites
- Git installed on your system
- GitHub account created
- GitHub repository created (empty or with README)

## Step-by-Step Instructions

### 1. Initialize Git Repository (if not already initialized)

```bash
cd D:\ganesha\Om\rl_proj\agent-warehouse-delivery
git init
```

### 2. Add All Files

```bash
git add .
```

This will add all files except those in `.gitignore`:
- ✅ Source code (`src/`)
- ✅ Configuration files (`requirements.txt`, `README.md`, `LICENSE`)
- ✅ Documentation (`RUN.md`, `GITHUB_SETUP.md`)
- ❌ Model files (`.pth` files - ignored)
- ❌ Logs (ignored)
- ❌ Old files (`f8.py`, `f9.py` - ignored)

### 3. Make Initial Commit

```bash
git commit -m "Initial commit: Two-Agent Warehouse Delivery RL project"
```

### 4. Add GitHub Remote Repository

Replace `YOUR_USERNAME` and `YOUR_REPO_NAME` with your actual GitHub username and repository name:

```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
```

**Example:**
```bash
git remote add origin https://github.com/yourusername/two-agent-warehouse-rl.git
```

### 5. Push to GitHub

```bash
git branch -M main
git push -u origin main
```

If you're using `master` branch instead:
```bash
git branch -M master
git push -u origin master
```

## Alternative: Using SSH (if you have SSH keys set up)

```bash
git remote add origin git@github.com:YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

## Complete Command Sequence

```bash
# Navigate to project directory
cd D:\ganesha\Om\rl_proj\agent-warehouse-delivery

# Initialize git (if needed)
git init

# Add all files
git add .

# Commit
git commit -m "Initial commit: Two-Agent Warehouse Delivery RL project

- Modular code structure with src/env and src/agents
- Fast and visual training modes
- Early stopping and model checkpointing
- Reward visualization and training logs
- MIT License"

# Add remote (replace with your repo URL)
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git

# Push to GitHub
git branch -M main
git push -u origin main
```

## If Repository Already Exists on GitHub

If your GitHub repository already has files (like README.md), you may need to pull first:

```bash
git pull origin main --allow-unrelated-histories
git push -u origin main
```

## Troubleshooting

### Authentication Issues

If you get authentication errors:

1. **Use Personal Access Token (PAT)**:
   - Go to GitHub → Settings → Developer settings → Personal access tokens
   - Generate a new token with `repo` permissions
   - Use token as password when prompted

2. **Or use GitHub CLI**:
   ```bash
   gh auth login
   ```

### Large Files

If you get errors about large files:
- Check `.gitignore` - model files (`.pth`) should be ignored
- If needed, use Git LFS for large files:
  ```bash
  git lfs install
  git lfs track "*.pth"
  ```

## What Gets Pushed

✅ **Will be pushed:**
- All source code (`src/` directory)
- Configuration files
- Documentation (README.md, LICENSE, etc.)
- Requirements file

❌ **Will NOT be pushed** (ignored by `.gitignore`):
- Model files (`.pth` files)
- Training logs (`.csv` files)
- Screenshots (can be regenerated)
- Old files (`f8.py`, `f9.py`)
- Python cache (`__pycache__/`)

## Verify What Will Be Pushed

Before pushing, check what files will be committed:

```bash
git status
git ls-files
```

## After Pushing

Your repository will be available at:
```
https://github.com/YOUR_USERNAME/YOUR_REPO_NAME
```

## Next Steps

1. Add a repository description on GitHub
2. Add topics/tags (e.g., `reinforcement-learning`, `dqn`, `pytorch`, `warehouse`)
3. Consider adding a GitHub Actions workflow for CI/CD
4. Add badges to README.md (if desired)
