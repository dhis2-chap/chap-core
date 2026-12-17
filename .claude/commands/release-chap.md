# Release Command

Create a new release for chap-core. Follow these steps:

> **A person must approve the PyPI upload by hand.** The "Upload to PyPI" workflow
> (step 7) runs in the `release` environment and waits until a member of the
> `chap-admins` team approves it on GitHub. Claude cannot approve it. Until
> someone does, the release exists on GitHub but not on PyPI. Tell the user this
> before starting and again after step 7.

## 1. Find the last release tag and changes

```bash
git tag -l 'v*' --sort=-v:refname | head -1
```

Then get commits since that tag:
```bash
git log <last-tag>..HEAD --oneline
```

## 2. Ask user for the new version

Present the list of changes and ask the user what version number to use (suggest patch/minor/major based on changes).

## 3. Generate release notes

Organize the commits into categories:
- **Highlights**: Major new features (1-2 sentences each)
- **Features**: New functionality
- **Bug Fixes**: Fixes
- **Documentation**: Doc changes (if significant)

Keep the notes concise.

Link entries to the public docs at https://chap.dhis2.org/chap-modeling-platform/
where a page covers the feature (CLI references, tutorials, setup guides). Find the
page under `docs/` and map `docs/<path>.md` to `<base>/<path>/`, and
`docs/<dir>/index.md` to `<base>/<dir>/` (add `#<heading-id>` for a specific
section). The public portal uses directory URLs even though `mkdocs.yml` in this repo
sets `use_directory_urls: false`. Only link pages listed in the `mkdocs.yml` nav, and check
that each URL returns 200 with `curl -sL -o /dev/null -w '%{http_code}' <url>`; a
page added in this release may not be published yet. Do not link
dhis2-chap.github.io/chap-core, which only hosts the README.

## 4. Update version in codebase

Edit `pyproject.toml` to update the version field (line 3).

Then run:
```bash
uv lock
```

## 5. Commit and push

```bash
git add pyproject.toml uv.lock
git commit -m "chore: bump version to <new-version>"
git push origin master
```

## 6. Create tag and GitHub release

```bash
gh release create v<new-version> --title "v<new-version>" --notes "<release-notes>"
```

Use a HEREDOC for the notes to preserve formatting.

## 7. Trigger PyPI upload and ask a person to approve it

```bash
gh workflow run "Upload to PyPI"
```

Then show the user the workflow status:
```bash
gh run list --workflow="Upload to PyPI" --limit=1
```

The run stops at "Waiting for review" until a member of the `chap-admins` team
approves the `release` environment deployment. Tell the user clearly, as its own
paragraph, that they must open the run URL and click **Review deployments** ->
**Approve and deploy**, or ask a chap-admin to do it. Give the run URL.

Before step 9, check that the run has finished and succeeded:
```bash
gh run list --workflow="Upload to PyPI" --limit=1 --json status,conclusion,url
```

If it is still `waiting`, remind the user again that the upload needs their
approval. In the final summary of the release, say whether the PyPI upload is
done or still waiting for approval.

## 8. Bump to the next dev version

Set the version in `pyproject.toml` to the next minor dev version (e.g. `2.5.0`
-> `2.6.0.dev0`), run `uv lock`, and open a draft PR on a `chore/` branch titled
`chore: bump version to <dev-version>`. The PyPI workflow builds the commit it was
dispatched on, so this does not affect the upload.

## 9. Announce on the Community of Practice

Ask the user whether to post a release announcement on the DHIS2 Community of
Practice (https://community.dhis2.org, Chap category). If they decline, stop here.

If they accept, check that the `discourse` plugin is installed:

```bash
claude plugin list | grep discourse@dhis2-chap
```

If it is not installed, ask the user to run these inside Claude Code, then
restart Claude Code so the skill loads:

```
/plugin marketplace add dhis2-chap/claude-plugins
/plugin install discourse@dhis2-chap
/discourse-setup
```

The marketplace lives at https://github.com/dhis2-chap/claude-plugins.
`/discourse-setup` registers the Discourse MCP server and generates an API key
for community.dhis2.org.

Once the plugin is available, invoke the `discourse` skill and draft the
announcement from the release notes in step 3, following the skill's writing
conventions. Save it as a draft in the Chap category and give the user the link
to their drafts page so they can review and publish it.

