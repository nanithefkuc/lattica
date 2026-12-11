# Contributing

Contributions start with an Issue and resolve through a linked Pull Request.
`CHANGELOG.md` is a concise user-facing release index following
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), not a decision
or implementation log.

## Branch model

`main` is the stable release line and the default branch. It takes no direct
commits; it changes only by merging `v1` through a pull request.

`v1` is the 1.x development line. Develop each change on its own branch and
open the pull request against `v1`.

A release bumps the version in `Cargo.toml` and dates its `CHANGELOG.md`
section on `v1`, then merges `v1` into `main`. After CI passes on that exact
commit, create a `vX.Y.Z` tag and publish its GitHub release with notes from
the changelog section. The `release: published` event triggers crates.io
trusted publishing, gated by approval of the `release` environment.
Manual retries use `workflow_dispatch` with the existing release tag.

## Pull requests and validation

Run the full validation gate before opening a pull request:

```sh
just validate
```

The pull request records the implemented resolution, deviations from the
Issue, tradeoffs, and the verification actually run. Partial work uses
`Refs #N`; a pull request closes an Issue only when it resolves it fully.
