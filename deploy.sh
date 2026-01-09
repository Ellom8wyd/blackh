#!/bin/bash
# ============================================================
# Schwarzschild Black Hole - GitHub Pages Deployment Script
# ============================================================
# This script automates deployment to GitHub Pages.
# Usage: ./deploy.sh [branch]
#   branch: Target branch (default: main)
# ============================================================

set -e  # Exit on error

# Configuration
DEFAULT_BRANCH="main"
BRANCH="${1:-$DEFAULT_BRANCH}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Black Hole Renderer - Deploy Script  ${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Check if git is available
if ! command -v git &> /dev/null; then
    echo -e "${RED}Error: git is not installed${NC}"
    exit 1
fi

# Check if we're in a git repository
if ! git rev-parse --is-inside-work-tree &> /dev/null; then
    echo -e "${YELLOW}Initializing git repository...${NC}"
    git init
    git branch -M "$BRANCH"
fi

# Show current status
echo -e "${BLUE}Current git status:${NC}"
git status --short

# Check for uncommitted changes
if [[ -n $(git status --porcelain) ]]; then
    echo ""
    echo -e "${YELLOW}Uncommitted changes detected.${NC}"
    read -p "Commit all changes? (y/n) " -n 1 -r
    echo ""

    if [[ $REPLY =~ ^[Yy]$ ]]; then
        git add .
        read -p "Commit message: " COMMIT_MSG
        COMMIT_MSG="${COMMIT_MSG:-Update black hole renderer}"
        git commit -m "$COMMIT_MSG"
        echo -e "${GREEN}Changes committed.${NC}"
    else
        echo -e "${YELLOW}Skipping commit.${NC}"
    fi
fi

# Check if remote exists
if ! git remote get-url origin &> /dev/null; then
    echo ""
    echo -e "${YELLOW}No remote 'origin' configured.${NC}"
    read -p "Enter GitHub repository URL: " REPO_URL

    if [[ -n "$REPO_URL" ]]; then
        git remote add origin "$REPO_URL"
        echo -e "${GREEN}Remote added.${NC}"
    else
        echo -e "${RED}No URL provided. Exiting.${NC}"
        exit 1
    fi
fi

# Push to remote
echo ""
echo -e "${BLUE}Pushing to ${BRANCH}...${NC}"

# Retry logic with exponential backoff
MAX_RETRIES=4
RETRY_COUNT=0
WAIT_TIME=2

while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    if git push -u origin "$BRANCH" 2>&1; then
        echo -e "${GREEN}Successfully pushed to ${BRANCH}!${NC}"
        break
    else
        RETRY_COUNT=$((RETRY_COUNT + 1))
        if [ $RETRY_COUNT -lt $MAX_RETRIES ]; then
            echo -e "${YELLOW}Push failed. Retrying in ${WAIT_TIME}s... (attempt ${RETRY_COUNT}/${MAX_RETRIES})${NC}"
            sleep $WAIT_TIME
            WAIT_TIME=$((WAIT_TIME * 2))
        else
            echo -e "${RED}Push failed after ${MAX_RETRIES} attempts.${NC}"
            exit 1
        fi
    fi
done

# Check if gh CLI is available for Pages setup
if command -v gh &> /dev/null; then
    echo ""
    echo -e "${BLUE}GitHub CLI detected. Checking Pages status...${NC}"

    # Check if authenticated
    if gh auth status &> /dev/null; then
        # Get repo name
        REPO=$(git remote get-url origin | sed -E 's/.*github\.com[:/](.+)(\.git)?$/\1/' | sed 's/\.git$//')

        # Try to enable Pages (may fail if already enabled)
        echo -e "${BLUE}Ensuring GitHub Pages is enabled...${NC}"
        gh api -X PUT "repos/${REPO}/pages" \
            -f source='{"branch":"'${BRANCH}'","path":"/"}' 2>/dev/null || true

        # Get Pages URL
        PAGES_URL=$(gh api "repos/${REPO}/pages" --jq '.html_url' 2>/dev/null || echo "")

        if [[ -n "$PAGES_URL" ]]; then
            echo ""
            echo -e "${GREEN}========================================${NC}"
            echo -e "${GREEN}  Deployment Complete!                  ${NC}"
            echo -e "${GREEN}========================================${NC}"
            echo ""
            echo -e "Your site is available at:"
            echo -e "${BLUE}${PAGES_URL}${NC}"
            echo ""
            echo -e "${YELLOW}Note: It may take a few minutes for changes to appear.${NC}"
        fi
    else
        echo -e "${YELLOW}gh CLI not authenticated. Run 'gh auth login' for auto Pages setup.${NC}"
    fi
else
    echo ""
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}  Push Complete!                        ${NC}"
    echo -e "${GREEN}========================================${NC}"
    echo ""
    echo -e "To enable GitHub Pages:"
    echo -e "1. Go to your repository on GitHub"
    echo -e "2. Navigate to Settings → Pages"
    echo -e "3. Select Source: '${BRANCH}' branch, '/ (root)' folder"
    echo -e "4. Click Save"
    echo ""
fi

echo -e "${BLUE}Done!${NC}"
