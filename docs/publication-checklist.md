# Safe publication checklist

## Ownership and accuracy

- [ ] All code owners and teammates agree to publication and attribution.
- [ ] Course and university publication requirements have been checked.
- [ ] The license is selected by the owners and its exact text is included.
- [ ] README features, filenames, commands, screenshots, and results match the code.
- [ ] Documentation status notices are updated only after verification.

## Files and history

- [ ] Private source documents, transcripts, uploaded files, databases, model caches, logs, and personal details are excluded or explicitly cleared for redistribution.
- [ ] Real `.env` files, Streamlit secrets, credentials, access tokens, and private keys are excluded.
- [ ] Notebook outputs, screenshots, configuration files, and source URLs have been reviewed for sensitive content.
- [ ] A secret scanner has checked both the proposed files and any existing Git history. Findings are reviewed without copying secrets into reports.
- [ ] Any exposed credentials have been revoked or rotated; deleting a file alone does not resolve an exposure.
- [ ] `.gitignore` is checked against actual local output paths. It does not remove already tracked files.

## Reproducibility

- [ ] Requirements contain tested dependency versions rather than inferred package names.
- [ ] A clean installation, ingestion, interface launch, and evaluation have succeeded.
- [ ] Environment variable names, model identifiers, data access, and exact commands are documented.
- [ ] Results identify the dataset, configuration, metrics, hardware, and limitations.

## Final local review

After intentionally initializing a repository locally, stage specific reviewed paths rather than the entire workspace. Review `git status --short`, `git diff --cached --stat`, and `git diff --cached` locally. Confirm that only intended files are staged and that no existing history contains sensitive material.

Creating a public repository and pushing files is a separate step. Review the final staged contents, visibility, repository name, license, and contributor credits before authorizing publication. Nothing in this scaffold performs a commit, upload, or publication.
