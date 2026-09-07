# Versioning 101 — a basic Git command guide

Git is the usual way teams **version** source code: a history of snapshots you can share, branch, and undo. This guide is the daily command set, not a complete Git manual.

**How this is ordered.** Everyday commands come first (status, stage, commit, pull, push). Setup (`init`, clone, first remote) comes next — you do it less often, and it uses those same ideas. Branches, stash, conflicts, and rollback come last because they build on a working commit/push loop.

Commands below assume a terminal in the project folder. GitHub examples use `origin` as the remote name; substitute if your team uses something else.

---

## Contents

1. [What Git is keeping track of](#1-what-git-is-keeping-track-of)
2. [Switching accounts from the command line](#2-switching-accounts-from-the-command-line)
3. [Seeing where you are (status, branch, repo name)](#3-seeing-where-you-are-status-branch-repo-name)
4. [Staging](#4-staging)
5. [Committing](#5-committing)
6. [Diff and history](#6-diff-and-history)
7. [Pull](#7-pull)
8. [Fetch](#8-fetch)
9. [Push](#9-push)
10. [Starting a repo: `git init`](#10-starting-a-repo-git-init)
11. [Cloning an existing repo](#11-cloning-an-existing-repo)
12. [Pushing a local repo to a remote that does not exist yet](#12-pushing-a-local-repo-to-a-remote-that-does-not-exist-yet)
13. [Pushing to a remote branch that already exists](#13-pushing-to-a-remote-branch-that-already-exists)
14. [Creating and switching branches](#14-creating-and-switching-branches)
15. [Merging branches](#15-merging-branches)
16. [Deleting branches](#16-deleting-branches)
17. [Stash](#17-stash)
18. [Resolving conflicts](#18-resolving-conflicts)
19. [Rolling back](#19-rolling-back)
20. [Everyday extras](#20-everyday-extras)
21. [Command cheat sheet](#21-command-cheat-sheet)
22. [Glossary of terms](#glossary-of-terms)
23. [Command quick reference](#23-command-quick-reference)

---

## 1. What Git is keeping track of

[← Back to Contents](#contents)

A **repository** (repo) is a project folder plus a hidden `.git` directory that stores history.

Work can sit in four places:

| Place | What it is |
| --- | --- |
| **Working tree** | Files on disk as you edit them |
| **Staging area** (index) | The snapshot you have marked for the next commit |
| **Local repo** | Commits on your machine (branches, history) |
| **Remote** | A copy on a host (GitHub, GitLab, Bitbucket, etc.) |

A **commit** is a saved snapshot with a message, an author, and a parent commit. A **branch** is a movable label pointing at a commit (usually `main` or `master` for the default line of work).

**One-time identity** (needed before your first commit on a machine):

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

`--global` applies to all repos for your OS user. Omit it to set identity for this repo only.

Commit name and email are **not** the same as which GitHub account can push. See [section 2](#2-switching-accounts-from-the-command-line).

---

## 2. Switching accounts from the command line

[← Back to Contents](#contents)

Two separate settings get mixed up. You often need to change **both**.

| What | What it controls | How you see it |
| --- | --- | --- |
| **Git identity** | Name and email written on new commits | `git config user.name` / `user.email` |
| **GitHub login** | Which account may `clone`, `pull`, `push`, and use `gh` | `gh auth status` |

A work `gh` login with a personal `user.email` (or the reverse) is a common mistake. The commit author can be account A while the push is account B.

### See who you are right now

```bash
gh auth status
git config --show-origin --get user.name
git config --show-origin --get user.email
```

`gh auth status` prints the GitHub user the CLI will use. `--show-origin` tells you whether the name/email came from this repo or from `--global`.

Username only:

```bash
gh api user --jq .login
```

### Switch the GitHub CLI account

Log in an extra account (browser or token). `gh` can keep more than one:

```bash
gh auth login
```

Pick among accounts already logged in (`gh` 2.40+):

```bash
gh auth switch
```

Log out the active account:

```bash
gh auth logout
```

Then run `gh auth status` again. New `gh repo create` / `gh pr` calls use the account you switched to.

### Switch Git commit name and email

**This repo only** (usual when work and personal repos share one laptop):

```bash
git config user.name "Your Name"
git config user.email "you@work.com"
```

**All repos** for this OS user:

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

Repo-level values override `--global`. After a switch, make a test commit and check `git log -1` so the author line is the one you intended.

### If `git push` still uses the old account

`gh auth switch` does not always update the password Git uses for HTTPS. On Windows the old GitHub login often sits in **Credential Manager**.

- **HTTPS remotes:** sign in again (`gh auth login` and choose HTTPS), or remove the stored `github.com` credential and push once so Git prompts. Confirm the remote is the account you want: `git remote -v`.
- **SSH remotes:** Git uses the key, not `gh`. Different accounts need different keys (and usually a `~/.ssh/config` `Host` alias). Point `origin` at that host, for example `git@github.com-work:org/repo.git`.

### Check after switching

```bash
gh auth status
git config --get user.email
git remote -v
```

The `gh` user should own (or have access to) the `origin` URL, and `user.email` should be the address you want on the next commit.

---

## 3. Seeing where you are (status, branch, repo name)

[← Back to Contents](#contents)

This is the most-used Git command, and the first thing to run when you are unsure.

```bash
git status
```

It tells you the current **branch**, whether you are ahead/behind the remote, and which files are unstaged, staged, or untracked.

### Current branch

Try these in order if one prints nothing.

```bash
git status
git branch --show-current
git rev-parse --abbrev-ref HEAD
git symbolic-ref --short HEAD
git branch
git branch -a
```

| Command | What you get |
| --- | --- |
| `git status` | First line is `On branch NAME`. Also says if there are **no commits yet** |
| `git branch --show-current` | Only the current branch name |
| `git rev-parse --abbrev-ref HEAD` | Same: short name of `HEAD` (not the full commit hash) |
| `git symbolic-ref --short HEAD` | Current branch name; errors if you are not on a branch |
| `git branch` | Local branches, `*` next to the current one |
| `git branch -a` | Local **and** remote-tracking branches |

**If `git branch` prints nothing:** you are probably in a repo that has **not had a first commit yet**. Until that commit exists, Git has no branch list to show. `git status` still works (`On branch main` / `No commits yet`). `git branch --show-current` usually still prints the name.

Other reasons for empty or confusing output:

| What you see | Likely cause |
| --- | --- |
| `fatal: not a git repository` | You are not inside a project with a `.git` folder |
| `HEAD` or a hash instead of a name | **Detached HEAD** — you checked out a commit, not a branch |
| Only remote names (`remotes/origin/...`) with `-a` | Local branch was never created; `git switch branch-name` to make/use one |

### Name and location of the current repo

The **local repo name** is usually the folder that contains `.git`:

```bash
git rev-parse --show-toplevel
```

`--show-toplevel` prints the root of the working tree (the folder that contains `.git`), for example `/home/you/CUSTOM_TEXT_BOOKS`. The last segment of that path is the directory name.

On bash / WSL, the folder name only:

```bash
basename "$(git rev-parse --show-toplevel)"
```

On PowerShell:

```powershell
Split-Path -Leaf (git rev-parse --show-toplevel)
```

### Remote name(s) and URL

The name people mean by “the repo on GitHub” is the **remote URL**, not the folder:

```bash
git remote -v
```

`-v` is **verbose**: list each remote’s fetch and push URLs, not only the name.

```
origin  git@github.com:org/CUSTOM_TEXT_BOOKS.git (fetch)
origin  git@github.com:org/CUSTOM_TEXT_BOOKS.git (push)
```

- **`origin`** — the usual name of the main remote
- The path after the host (`org/CUSTOM_TEXT_BOOKS`) is the **remote repo name**

More detail on `origin`:

```bash
git remote show origin
git config --get remote.origin.url
```

`--get` prints the value of one config key (`remote.origin.url` is the URL of `origin`).

If `git remote -v` is empty, this clone has **no remote yet** — see [section 12](#12-pushing-a-local-repo-to-a-remote-that-does-not-exist-yet).

### Am I inside a repo?

```bash
git rev-parse --is-inside-work-tree
```

`--is-inside-work-tree` prints `true` if the current directory is inside a Git working tree.

---

## 4. Staging

[← Back to Contents](#contents)

**Staging** chooses which changes go into the *next* commit. You can commit some files and leave others uncommitted.

```bash
git add path/to/file.md
git add src/                  # a directory
git add .                     # everything in this folder and below (respects .gitignore)
```

See what is staged vs not:

```bash
git status
git diff                      # unstaged changes
git diff --staged             # already staged
```

`--staged` (also `--cached`) means “look at the index,” not the unstaged working tree.

**Unstage** (keep the file edits; only remove them from the index):

```bash
git restore --staged path/to/file.md
```

`--staged` here unstages the path but leaves the file contents as they are.

Stage hunk-by-hunk (interactive):

```bash
git add -p
```

`-p` is **patch**: Git shows each hunk and you choose whether to stage it.

Do not `git add` secrets (`.env`, keys, credentials). Put them in `.gitignore` first — [Everyday extras](#20-everyday-extras).

---

## 5. Committing

[← Back to Contents](#contents)

A **commit** records whatever is currently staged.

```bash
git commit -m "Explain why this change exists."
```

`-m` is **message**: the commit message on the command line. If you omit `-m`, Git opens an editor for a longer message.

**Good messages** say *why*, not only *what*: “Allow empty search results on the patients list” is better than “fix.”

Commit only after `git status` looks right. Unstaged files will **not** be in that commit.

### Amend the last commit (local only)

If the last commit is **yours**, has **not been pushed**, and you forgot a file or a typo in the message:

```bash
git add forgotten.md
git commit --amend --no-edit    # keep the same message
git commit --amend -m "New message"
```

`--amend` replaces the last commit instead of creating a new one. `--no-edit` keeps the existing message; `-m` supplies a new one.

Do **not** amend commits that are already on a shared remote unless the team explicitly rewrites that branch. Amending changes the commit hash; everyone else still has the old one.

---

## 6. Diff and history

[← Back to Contents](#contents)

```bash
git diff                      # unstaged vs last commit
git diff --staged             # staged vs last commit
git diff main                 # this branch vs main
git diff main...HEAD          # changes on this branch since it split from main
```

```bash
git log                       # full log (pager; quit with q)
git log --oneline -15         # last 15 commits, short
git log --oneline --graph --all --decorate
```

- `--oneline` — one line per commit (short hash + subject)
- `-15` — show 15 commits (same as `-n 15`)
- `--graph` — ASCII drawing of the branch history
- `--all` — every branch and tag, not only the current branch
- `--decorate` — label commits with ref names (`HEAD`, `main`, tags)

Show one commit:

```bash
git show HEAD                 # latest commit
git show abc1234              # by hash prefix
```

Who last touched a line:

```bash
git blame path/to/file.md
```

---

## 7. Pull

[← Back to Contents](#contents)

**`git pull`** updates your **current branch** from its remote tracking branch. It is `fetch` + integrate (usually a merge).

```bash
git pull
```

Equivalent to: fetch `origin`, then merge `origin/main` if you are on `main` and it tracks `origin/main`.

Pull a named branch:

```bash
git pull origin main
```

**Before pulling:** commit or [stash](#17-stash) local work. Pull with uncommitted edits on the same lines often causes conflicts or a refused merge.

If Git says your branch has no upstream:

```bash
git push -u origin BRANCH     # set tracking, then later git pull is enough
```

`-u` is `--set-upstream`: remember that this local branch tracks `origin/BRANCH`, so later `git pull` / `git push` need no extra arguments.

**Pull with rebase** (linear history; optional):

```bash
git pull --rebase
```

`--rebase` replays your local commits on top of the remote instead of creating a merge commit. If you are new to Git, prefer plain `git pull` (merge) until you are comfortable with [conflicts](#18-resolving-conflicts).

---

## 8. Fetch

[← Back to Contents](#contents)

**`git fetch`** downloads new commits from the remote **without changing your working tree**. Safe to run anytime.

```bash
git fetch
git fetch origin
git fetch --all
```

`--all` fetches from **every remote**, not only `origin`.

After fetch, compare:

```bash
git status                    # “ahead N, behind M” if tracking is set
git log --oneline HEAD..origin/main    # commits on remote you do not have
git log --oneline origin/main..HEAD    # local commits not on remote
```

**Pull vs fetch**

| Command | Downloads remote commits? | Updates your files / current branch? |
| --- | :---: | :---: |
| `git fetch` | Yes | No |
| `git pull` | Yes | Yes (merge or rebase into the current branch) |

Use fetch when you want to **look** before integrating (review `origin/main`, then merge). Use pull when you already intend to update this branch.

---

## 9. Push

[← Back to Contents](#contents)

**`git push`** sends your local commits to a remote.

```bash
git push
```

First push of a new branch, and set tracking:

```bash
git push -u origin BRANCH
```

After `-u` (`--set-upstream`; first used in [section 7](#7-pull)), later `git push` and `git pull` know which remote branch to use.

Push to a named remote/branch:

```bash
git push origin main
```

Git will refuse a push if the remote has commits you do not have. **Pull (or fetch + merge) first**, then push. Do not `--force` (`-f`: overwrite the remote branch even if that discards remote commits) to `main` / `master` on a shared repo.

Force-with-lease is an advanced rewrite of a **personal** remote branch; skip it until you know why you need it.

---

## 10. Starting a repo: `git init`

[← Back to Contents](#contents)

Turn the current folder into a new Git repo (no history yet):

```bash
cd my-project
git init
```

Prefer a `main` default branch (newer Git):

```bash
git init -b main
```

`-b` sets the **initial branch name** (`main` instead of Git’s older default, `master`).

Then: add files → commit (sections 4–5). `init` does **not** create a GitHub/GitLab project; that is [section 12](#12-pushing-a-local-repo-to-a-remote-that-does-not-exist-yet).

Check that it worked:

```bash
git status
ls -a                         # you should see .git
```

If the folder is already a repo, `git init` is mostly a no-op (it reinitializes; it does not delete history).

---

## 11. Cloning an existing repo

[← Back to Contents](#contents)

**Clone** copies a remote repo (history, branches, remotes) onto your machine:

```bash
git clone git@github.com:org/repo.git
git clone https://github.com/org/repo.git
```

That creates a `repo/` folder, sets `origin`, and checks out the default branch.

Clone into a specific directory name:

```bash
git clone git@github.com:org/repo.git my-folder
```

Shallow clone (latest snapshot only — faster, less history):

```bash
git clone --depth 1 git@github.com:org/repo.git
```

`--depth 1` is a **shallow clone**: only the latest commit, not the full history.

---

## 12. Pushing a local repo to a remote that does not exist yet

[← Back to Contents](#contents)

You have a local repo (`git init` + commits) and need it on GitHub/GitLab. Either **create** the remote and push (A or B), or **connect** to a remote that already exists and is empty (C).

### Option A — GitHub CLI (simplest if `gh` is logged in)

See which GitHub account the CLI is using:

```bash
gh auth status
```

That prints the host (`github.com`), the **logged-in username**, token source, and scopes. Username only:

```bash
gh api user --jq .login
```

`--jq` is a **jq filter**: print only the JSON field `.login` (the username).

If you are not logged in, `gh auth login` starts the browser/token flow.

From inside the local repo:

```bash
git branch -M main
gh repo create REPO_NAME --private --source=. --remote=origin --push
```

`-M` on `git branch` is `--move --force`: **rename the current branch**, even if `main` already exists. Run it while you are on `master` (or whatever the local default is named).

`gh repo create` flags:

| Flag | Meaning |
| --- | --- |
| `--private` | Create a private repo (`--public` for a public one) |
| `--source=.` | Use the current directory as the project |
| `--remote=origin` | Name the new remote `origin` |
| `--push` | Push the local commits after creating the repo |

### Option B — Create the empty repo in the website, then connect

1. On GitHub/GitLab, **New repository**. Do **not** add a README, `.gitignore`, or license if you already have local commits (that would create a different first commit and you would need to pull/merge before pushing).
2. Copy the URL ([https://github.com/jjones3000/CUSTOM_TEXTBOOKS.git](https://github.com/jjones3000/CUSTOM_TEXTBOOKS.git) or the SSH form `git@github.com:jjones3000/CUSTOM_TEXTBOOKS.git`).
3. In the local repo:

```bash
git branch -M main
git remote add origin https://github.com/jjones3000/CUSTOM_TEXTBOOKS.git
git remote -v
git add .
git status
git commit -m "Initial commit."
git push -u origin main
```

`git add .` stages the project (respects `.gitignore`). `git status` is the check before you commit. **`git push` needs at least one local commit.** If you skip `add` / `commit`, Git says `src refspec main does not match any` and `git branch` prints nothing.

If you already have commits, skip `add` / `commit` and only push.

`-M` is explained in Option A. `-v` is verbose remotes ([section 3](#3-seeing-where-you-are-status-branch-repo-name)); `-u` sets upstream ([section 7](#7-pull)).

If `origin` already exists and is wrong:

```bash
git remote remove origin
git remote add origin URL
```

Or change the URL:

```bash
git remote set-url origin URL
```

### Option C — Remote already exists and is empty

The GitHub/GitLab repo is already created. It must be **empty**: no README, `.gitignore`, or license (those would be a first commit on the remote, and a plain push would be rejected).

From inside the local repo, copy the remote URL from the repo page. Example: the empty remote [jjones3000/CUSTOM_TEXTBOOKS](https://github.com/jjones3000/CUSTOM_TEXTBOOKS.git):

```bash
git branch -M main
git remote add origin https://github.com/jjones3000/CUSTOM_TEXTBOOKS.git
git remote -v
git add .
git status
git commit -m "Initial commit."
git push -u origin main
```

`-M` means “rename the current branch, even if `main` already exists.” Run it while you are on `master`, then the `git remote add` / `add` / `commit` / `git push -u` lines. If there is no commit yet, `git push -u origin main` fails with `src refspec main does not match any`.

- `-M` — `--move --force` (first used in Option A)
- `-v` — verbose: show remote URLs
- `-u` — `--set-upstream`: this local `main` tracks `origin/main`

Same remote over SSH: `git@github.com:jjones3000/CUSTOM_TEXTBOOKS.git`.

If `origin` is already set to the right URL, skip `git remote add` and only push:

```bash
git remote -v
git push -u origin main
```

If `origin` exists but points at the wrong URL:

```bash
git remote set-url origin https://github.com/jjones3000/CUSTOM_TEXTBOOKS.git
git push -u origin main
```

If the remote is **not** empty (it already has a commit), pull first, then push:

```bash
git pull origin main --allow-unrelated-histories
git push -u origin main
```

`--allow-unrelated-histories` lets Git merge two histories that do not share a common commit (your local repo vs a remote that already has its own first commit).

Resolve any [conflicts](#18-resolving-conflicts), then push. Prefer creating the remote empty so you can skip this merge.

If the **repo** already exists and you created a **branch** in the GitHub website (not a new empty repo), skip this section and use [section 13](#13-pushing-to-a-remote-branch-that-already-exists).

---

## 13. Pushing to a remote branch that already exists

[← Back to Contents](#contents)

The GitHub repo is already there. Someone (often you) created a **branch in the website** — Branch dropdown → **New branch**, or the branch box on a pull-request screen. That branch exists on `origin`. Your laptop does not have it yet, or you have local commits you want on that branch.

This is not [section 12](#12-pushing-a-local-repo-to-a-remote-that-does-not-exist-yet) (creating a whole new repo). You only need `fetch`, a local branch that **tracks** the web branch, then `push`.

### 1. See the web branch

`origin` must already point at that repo (`git remote -v`). Then:

```bash
git fetch origin
git branch -a
```

`fetch` downloads new remote branch names without merging. You should see `remotes/origin/BRANCH` (the name you typed in the website).

If that name is missing, you are logged into the wrong account, `origin` is the wrong URL, or the branch was not created. Check `gh auth status` and the repo page.

### 2. Work on that branch locally

```bash
git switch BRANCH
```

If `BRANCH` exists only on the remote, recent Git creates a local branch with the same name and sets it to track `origin/BRANCH`.

Older Git, or if `switch` complains:

```bash
git switch -c BRANCH --track origin/BRANCH
```

`-c` creates the local branch; `--track` ties `git pull` / `git push` to `origin/BRANCH`.

### 3. Commit and push

```bash
git add -p
git commit -m "Message."
git push
```

After tracking is set, plain `git push` is enough. First time, if Git says there is no upstream:

```bash
git push -u origin BRANCH
```

### You already have commits on another local branch

You did the work on `main` (or `feature/old`) and the website branch is `feature/web`.

**Option A — move your current commits onto the web branch**

```bash
git fetch origin
git switch BRANCH
git merge main
git push
```

Use the local branch that actually has your commits in place of `main`. Resolve [conflicts](#18-resolving-conflicts) if Git stops.

**Option B — push this branch under the website name** (no local rename):

```bash
git push -u origin HEAD:BRANCH
```

`HEAD:BRANCH` means “my current commit, named `BRANCH` on the remote.” Later pulls are easier if you then `git switch BRANCH` as in step 2.

### Push rejected (`non-fast-forward`)

The website branch has a commit you do not have (a README, a default file, or someone else’s push). Bring those commits in, then push:

```bash
git pull origin BRANCH
git push
```

Do not `git push --force` onto a shared branch unless the team asked for it.

---

## 14. Creating and switching branches

[← Back to Contents](#contents)

Work on a **branch** so `main` stays stable until you merge. If the branch was created in the GitHub website and you only need to push to it, use [section 13](#13-pushing-to-a-remote-branch-that-already-exists).

**List branches** (`*` is current; remotes too with `-a`):

```bash
git branch
git branch -a
```

`-a` is **all**: local branches plus remote-tracking branches (`origin/main`, and so on).

**Create and switch** (modern):

```bash
git switch -c feature/login-alert
```

`-c` is **create**: make `feature/login-alert` and switch to it.

Older equivalent: `git checkout -b feature/login-alert` (`-b` on `checkout` also means create-and-switch; different from `git init -b`).

**Switch** to an existing branch:

```bash
git switch main
git switch feature/login-alert
```

Git will not switch if you have conflicting uncommitted changes; commit, stash, or discard them first.

**Create a local branch that tracks a remote branch** you fetched but do not have locally:

```bash
git fetch origin
git switch feature/login-alert    # often enough if origin has it
```

If Git does not find it:

```bash
git switch -c feature/login-alert --track origin/feature/login-alert
```

`--track` sets the new local branch’s **upstream** to that remote branch (`git pull` / `git push` then know where to go).

Naming: `feature/…`, `fix/…`, `jj/short-description` — follow the team’s convention.

---

## 15. Merging branches

[← Back to Contents](#contents)

**Merge** brings another branch’s commits into the branch you are on.

Typical flow: finish the feature branch, then merge it into `main`.

```bash
git switch main
git pull                      # update main first
git merge feature/login-alert
```

If Git can combine histories cleanly, you get either:

- a **fast-forward** (`main` simply moves forward), or
- a **merge commit** (a commit with two parents).

Then push `main`:

```bash
git push
```

**Abort** a merge that has not been committed yet:

```bash
git merge --abort
```

`--abort` stops the merge and returns the tree to how it was before `git merge`.

Merging `main` *into* your feature branch (to catch up before a pull request) is the same commands with the branches swapped:

```bash
git switch feature/login-alert
git merge main
```

Many teams merge via a **pull request / merge request** on GitHub/GitLab instead of merging `main` locally. The Git commands are the same; the host just runs them after review.

---

## 16. Deleting branches

[← Back to Contents](#contents)

After a merge, the feature branch is often deleted so the branch list stays small.

**Local** (safe: Git refuses if the branch is not fully merged):

```bash
git branch -d feature/login-alert
```

`-d` is **delete**, but only if the branch is fully merged.

Force delete local (unmerged work will be harder to find):

```bash
git branch -D feature/login-alert
```

`-D` is force-delete (`-d --force`): delete even if not merged.

You cannot delete the branch you are currently on; `git switch main` first.

**Remote:**

```bash
git push origin --delete feature/login-alert
```

`--delete` removes that **branch on the remote** (not your local copy).

Prune stale remote-tracking names after others delete branches:

```bash
git fetch --prune
```

`--prune` deletes local remote-tracking names (`origin/…`) whose branches no longer exist on the remote.

---

## 17. Stash

[← Back to Contents](#contents)

**Stash** shelves uncommitted changes so you can switch branches or pull with a clean tree, then restore the edits later.

```bash
git stash                     # stash tracked changes
git stash push -m "wip: alert copy"
git stash -u                  # include untracked files
```

`-m` is the stash **message** (same idea as `git commit -m`). `-u` is `--include-untracked`: also stash new files Git is not tracking yet. This `-u` is not the same as `git push -u`.

```bash
git stash list
git stash pop                 # apply latest stash and remove it from the list
git stash apply stash@{0}     # apply but keep the stash
git stash drop stash@{0}
git stash show -p stash@{0}   # diff of that stash
```

`-p` here is **patch**: print the stash as a diff. (`stash@{0}` is the latest stash.)

If `pop` / `apply` hits conflicts, resolve them like a merge ([section 18](#18-resolving-conflicts)), then `git stash drop` if you used `apply` and you are done with that stash.

Stash is for **short-lived** WIP. If the work should be saved for days, commit on a branch instead.

---

## 18. Resolving conflicts

[← Back to Contents](#contents)

A **conflict** means Git cannot combine two edits to the same lines (or one side deleted a file the other edited). Common after `merge`, `pull`, `rebase`, or `stash pop`.

1. Git stops and `git status` lists **unmerged** files.
2. Open each file. Look for markers:

```
<<<<<<< HEAD
your current branch’s version
=======
the incoming version
>>>>>>> feature/login-alert
```

3. Edit until the file is the version you want. **Delete the marker lines.**
4. Stage the resolved file:

```bash
git add path/to/file.md
```

5. Continue:

```bash
git status                    # should say all conflicts fixed
git commit                    # finishes a merge (message is pre-filled)
```

If you were rebasing: `git rebase --continue` instead of `git commit`. `--continue` means “conflicts are fixed; keep going.”

**Give up and return to pre-merge state:**

```bash
git merge --abort
```

**During a rebase:** `git rebase --abort` (`--abort` is the same idea as on merge: give up and restore the pre-rebase state).

Tools: `git mergetool` opens a configured diff tool. Many people resolve in the editor or IDE instead.

**Do not** leave conflict markers in committed files. Search for `<<<<<<<` before you commit.

---

## 19. Rolling back

[← Back to Contents](#contents)

“Undo” depends on **whether the commit was pushed** and **whether you need to keep the file contents**. Prefer the safest option that does the job.

### Uncommitted changes (safest)

Throw away **unstaged** edits to a file (cannot be undone easily):

```bash
git restore path/to/file.md
```

Unstage, keep edits: `git restore --staged path/to/file.md` ([section 4](#4-staging)).

Restore a file to last commit (staged and unstaged):

```bash
git restore --source=HEAD --staged --worktree path/to/file.md
```

`--source=HEAD` takes the file from the last commit. `--staged` updates the index. `--worktree` also overwrites the file on disk.

### Undo a commit that is already on the remote (safe for shared branches)

**`git revert`** adds a *new* commit that reverses an old one. History stays intact; collaborators do not need a force-push.

```bash
git revert HEAD               # revert the latest commit
git revert abc1234            # revert a specific commit
git push
```

### Undo a commit that exists only on your machine

**`git reset`** moves the current branch pointer. Default is mixed reset.

```bash
git reset --soft HEAD~1       # remove last commit; keep changes staged
git reset HEAD~1              # mixed: remove last commit; keep changes unstaged
git reset --hard HEAD~1       # remove last commit and discard those changes
```

`HEAD~1` means “one commit before current HEAD.”

- `--soft` — move `HEAD` only; keep the index and working tree (changes stay staged)
- mixed (the default; no flag) — move `HEAD` and reset the index; keep the working tree (changes stay unstaged)
- `--hard` — move `HEAD`, reset the index, **and** discard the working tree

`--hard` destroys uncommitted work on tracked files. Do not `--hard` if you might still need those edits. Do not reset commits that others have already pulled — use `revert` instead.

### Restore one file from an old commit

```bash
git restore --source=abc1234 -- path/to/file.md
```

`--source=abc1234` takes the file from that commit. `--` ends the options so Git treats everything after it as a path.

Then commit if you want that content on the current branch.

### Find a “lost” commit

```bash
git reflog
```

Reflog lists where HEAD has been. You can `git switch -c recovery abc1234` or `git reset --hard abc1234` to a hash you still see there (local only; reflog is not pushed).

---

## 20. Everyday extras

[← Back to Contents](#contents)

### `.gitignore`

A `.gitignore` file lists paths Git should not track (`node_modules/`, `.env`, build output). Create or edit it at the repo root, then:

```bash
git add .gitignore
git commit -m "Ignore local env files and dependencies."
```

If a file was **already committed**, ignoring it is not enough. Remove it from Git’s index but keep it on disk:

```bash
git rm --cached path/to/secret.env
```

`--cached` updates the **index only**: Git stops tracking the file, but the copy on disk stays.

Then commit. Rotate any secrets that were already pushed.

### Remove or rename (Git-aware)

```bash
git rm path/to/old.md
git mv old-name.md new-name.md
```

### Tags (named snapshots, often releases)

```bash
git tag v1.0.0
git push origin v1.0.0
```

### Who can see what: `main` vs your branch

Work on a feature branch, push that branch, open a pull request, merge on the host. Avoid committing straight to `main` unless the team does that on purpose.

### Short help

```bash
git help status
git status -h
```

`-h` is **short help** for that command (flags only). `git help status` opens the full manual page.

---

## 21. Command cheat sheet

[← Back to Contents](#contents)

Daily loop:

```bash
git status
git add -p                    # or git add <files>
git commit -m "Message."
git pull
git push
```

Orientation:

```bash
git status
git branch --show-current
git branch                    # empty if there are no commits yet
git rev-parse --show-toplevel
git remote -v
git log --oneline -10
gh auth status                # GitHub CLI: who you are logged in as
gh auth switch                # pick another logged-in GitHub account
```

Branches:

```bash
git switch -c feature/topic
git switch main
git merge feature/topic
git branch -d feature/topic
git push origin --delete feature/topic
```

Pause work:

```bash
git stash push -m "wip"
git stash pop
```

New local project → GitHub:

```bash
git init -b main
git add .
git commit -m "Initial commit."
gh repo create REPO --private --source=. --remote=origin --push
```

Local repo → already-created empty remote:

```bash
git branch -M main
git remote add origin https://github.com/jjones3000/CUSTOM_TEXTBOOKS.git
git add .
git status
git commit -m "Initial commit."
git push -u origin main
```

Remote branch already created on the website:

```bash
git fetch origin
git switch BRANCH
git add -p
git commit -m "Message."
git push
```

---

## Glossary of terms

[← Back to Contents](#contents)

**Amend** — Replace the most recent *local* commit (`git commit --amend`). Do not amend published shared history.

**Ahead / behind** — Your branch has commits the remote does not (ahead), or the remote has commits you do not (behind).

**Branch** — A named pointer to a commit. `main` is usually the default.

**Clone** — Copy a remote repo to your machine (`git clone`).

**Commit** — A snapshot of staged content plus metadata (author, message, parent).

**Conflict** — Overlapping edits Git cannot merge automatically.

**Detached HEAD** — HEAD points at a commit, not a branch. Fine for inspection; make a branch before committing if you want to keep the work.

**Fast-forward** — Merge where the target branch can simply move forward; no merge commit needed.

**Fetch** — Download remote commits without merging them into your current branch.

**HEAD** — The commit you have checked out (usually the tip of the current branch).

**Index / staging area** — The next-commit snapshot; populated by `git add`.

**Init** — Create a new `.git` directory in a folder (`git init`).

**Main / master** — Conventional names for the default branch. Prefer `main` on new repos.

**Merge** — Combine another branch’s history into the current branch.

**Origin** — Conventional name of the primary remote.

**Pull** — Fetch plus integrate (merge or rebase) into the current branch.

**Push** — Upload local commits to a remote branch.

**Rebase** — Replay commits on top of another tip. Rewrites hashes; avoid rebasing shared `main`.

**Reflog** — Local log of where HEAD has pointed; useful after a bad reset.

**Remote** — A named URL of another copy of the repo (`origin`).

**Repo / repository** — A project tracked by Git (working tree + `.git`).

**Reset** — Move the current branch to another commit; `--hard` also changes files on disk.

**Restore** — Restore files in the working tree or index from a commit or the index.

**Revert** — New commit that undoes an older commit; safe on shared branches.

**Staging** — Selecting changes for the next commit (`git add`).

**Stash** — Temporary shelf for uncommitted work.

**Tracking branch / upstream** — The remote branch `git pull` / `git push` use by default (`origin/main`).

**Untracked** — A file Git is not versioning yet (not in the last commit or the index).

**Working tree** — The files you edit in the project folder.

---

## 23. Command quick reference

[← Back to Contents](#contents)

All commands in this guide, in the same order as the sections above.

| Command | What it does |
| --- | --- |
| **Identity** | |
| `git config --global user.name "Your Name"` | Set your commit name for all repos on this machine |
| `git config --global user.email "you@example.com"` | Set your commit email for all repos on this machine |
| `git config user.email "you@work.com"` | Set commit email for **this repo only** |
| `git config --show-origin --get user.email` | Show the email Git will use, and which file it came from |
| **Switch accounts** | |
| `gh auth status` | Which GitHub account `gh` is logged in as |
| `gh auth login` | Log in (adds another account if one is already saved) |
| `gh auth switch` | Switch among logged-in GitHub accounts |
| `gh auth logout` | Log out the active GitHub account |
| `gh api user --jq .login` | Print the current GitHub username |
| **Where you are** | |
| `git status` | Current branch, ahead/behind, staged / unstaged / untracked files |
| `git branch --show-current` | Name of the current branch |
| `git rev-parse --abbrev-ref HEAD` | Same: current branch name |
| `git symbolic-ref --short HEAD` | Current branch name (fails if detached HEAD) |
| `git branch` | Local branches; `*` is current. Empty if there are no commits yet |
| `git branch -a` | Local and remote-tracking branches |
| `git rev-parse --show-toplevel` | Full path of the repo root |
| `basename "$(git rev-parse --show-toplevel)"` | Repo folder name only (bash / WSL) |
| `Split-Path -Leaf (git rev-parse --show-toplevel)` | Repo folder name only (PowerShell) |
| `git remote -v` | Remote names and fetch/push URLs |
| `git remote show origin` | Detail for the `origin` remote |
| `git config --get remote.origin.url` | URL of `origin` |
| `git rev-parse --is-inside-work-tree` | Prints `true` if this directory is in a Git repo |
| **Staging** | |
| `git add path/to/file.md` | Stage one file |
| `git add src/` | Stage a directory |
| `git add .` | Stage everything in this folder and below (respects `.gitignore`) |
| `git add -p` | Stage hunk-by-hunk (interactive) |
| `git diff` | Unstaged changes vs last commit |
| `git diff --staged` | Staged changes vs last commit |
| `git restore --staged path/to/file.md` | Unstage a file; keep the edits on disk |
| **Committing** | |
| `git commit -m "Message."` | Create a commit from whatever is staged |
| `git commit --amend --no-edit` | Redo last *local* commit; keep the same message |
| `git commit --amend -m "New message"` | Redo last *local* commit with a new message |
| **Diff and history** | |
| `git diff main` | This branch vs `main` |
| `git diff main...HEAD` | Changes on this branch since it split from `main` |
| `git log` | Full commit history (pager; quit with `q`) |
| `git log --oneline -15` | Last 15 commits, one line each |
| `git log --oneline --graph --all --decorate` | Graph of all branches |
| `git log --oneline HEAD..origin/main` | Commits on the remote you do not have |
| `git log --oneline origin/main..HEAD` | Local commits not on the remote |
| `git show HEAD` | Show the latest commit |
| `git show abc1234` | Show a commit by hash prefix |
| `git blame path/to/file.md` | Who last changed each line |
| **Pull, fetch, push** | |
| `git pull` | Fetch + merge (or rebase) into the current branch |
| `git pull origin main` | Pull a named remote branch |
| `git pull --rebase` | Pull by replaying your commits on top of the remote |
| `git fetch` | Download remote commits; do not change your files |
| `git fetch origin` | Fetch from `origin` |
| `git fetch --all` | Fetch from every remote |
| `git fetch --prune` | Fetch and drop stale remote-tracking branch names |
| `git push` | Upload local commits to the tracked remote branch |
| `git push -u origin BRANCH` | First push of a branch; set upstream tracking |
| `git push origin main` | Push to a named remote/branch |
| **Start, clone, remotes** | |
| `git init` | Turn this folder into a new repo |
| `git init -b main` | New repo with `main` as the default branch |
| `git clone git@github.com:org/repo.git` | Copy a remote repo (SSH) |
| `git clone https://github.com/org/repo.git` | Copy a remote repo (HTTPS) |
| `git clone git@github.com:org/repo.git my-folder` | Clone into a named directory |
| `git clone --depth 1 git@github.com:org/repo.git` | Shallow clone (latest snapshot only) |
| `git branch -M main` | Rename the current branch to `main` (`-M` = `--move --force`; run while on `master`) |
| `git remote add origin URL` | Add `origin` pointing at URL |
| `git remote remove origin` | Remove the `origin` remote |
| `git remote set-url origin URL` | Change `origin`’s URL |
| `git fetch origin` | Download remote branch names and commits; do not merge |
| `git switch BRANCH` | Switch to `BRANCH`; creates a local tracking branch if it exists only on `origin` |
| `git switch -c BRANCH --track origin/BRANCH` | Create a local branch that tracks the website branch |
| `git push -u origin HEAD:BRANCH` | Push the current commit to remote name `BRANCH` |
| **GitHub CLI** | |
| `gh auth status` | Which GitHub account `gh` is logged in as |
| `gh api user --jq .login` | Print only the GitHub username |
| `gh auth login` | Log in to GitHub (browser or token) |
| `gh auth switch` | Switch among logged-in GitHub accounts |
| `gh auth logout` | Log out the active GitHub account |
| `gh repo create REPO --private --source=. --remote=origin --push` | Create the GitHub repo, add `origin`, and push |
| **Branches** | |
| `git branch` | List local branches (`*` is current) |
| `git branch -a` | List local and remote-tracking branches |
| `git switch -c feature/topic` | Create a branch and switch to it |
| `git checkout -b feature/topic` | Older equivalent of `git switch -c` |
| `git switch main` | Switch to an existing branch |
| `git switch -c feature/topic --track origin/feature/topic` | Create a local branch that tracks a remote branch |
| `git merge feature/topic` | Merge that branch into the branch you are on |
| `git merge --abort` | Cancel a merge that has not been committed |
| `git branch -d feature/topic` | Delete a local branch (refuses if unmerged) |
| `git branch -D feature/topic` | Force-delete a local branch |
| `git push origin --delete feature/topic` | Delete a remote branch |
| **Stash** | |
| `git stash` | Shelf tracked uncommitted changes |
| `git stash push -m "wip"` | Stash with a message |
| `git stash -u` | Stash including untracked files |
| `git stash list` | List stashes |
| `git stash pop` | Apply the latest stash and remove it from the list |
| `git stash apply stash@{0}` | Apply a stash; keep it on the list |
| `git stash drop stash@{0}` | Delete a stash without applying it |
| `git stash show -p stash@{0}` | Diff of that stash |
| **Conflicts** | |
| `git add path/to/file.md` | After editing, mark a conflicted file resolved |
| `git commit` | Finish a merge (message is usually pre-filled) |
| `git rebase --continue` | Continue a rebase after resolving conflicts |
| `git rebase --abort` | Give up and return to pre-rebase state |
| `git mergetool` | Open the configured merge tool |
| **Undo / roll back** | |
| `git restore path/to/file.md` | Discard unstaged edits to a file |
| `git restore --source=HEAD --staged --worktree path/to/file.md` | Restore a file to last commit (staged and unstaged) |
| `git restore --source=abc1234 -- path/to/file.md` | Restore one file from an old commit |
| `git revert HEAD` | New commit that undoes the latest commit (safe on shared branches) |
| `git revert abc1234` | New commit that undoes a specific commit |
| `git reset --soft HEAD~1` | Remove last commit; keep changes staged |
| `git reset HEAD~1` | Remove last commit; keep changes unstaged |
| `git reset --hard HEAD~1` | Remove last commit and discard those changes |
| `git reflog` | Local log of where HEAD has been (find “lost” commits) |
| `git switch -c recovery abc1234` | New branch at a reflog / commit hash |
| **Everyday extras** | |
| `git rm --cached path/to/secret.env` | Stop tracking a file; keep it on disk |
| `git rm path/to/old.md` | Remove a file from disk and from Git |
| `git mv old-name.md new-name.md` | Rename a file (Git-aware) |
| `git tag v1.0.0` | Create a local tag |
| `git push origin v1.0.0` | Push a tag to `origin` |
| `git help status` | Manual page for a Git command |
| `git status -h` | Short flags help for a command |

---

*This is a basic command guide. Hosts (GitHub, GitLab) add pull requests, protections on `main`, and CI — they sit on top of these same Git operations.*
