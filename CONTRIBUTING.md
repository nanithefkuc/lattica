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
section on `v1`, then merges `v1` into `main`. When CI passes on that `main`
commit, the publish workflow releases the new version to crates.io, tags it
`vX.Y.Z`, and creates the GitHub release from the changelog section. A merge
into `main` that does not bump the version publishes nothing.

## Pull requests and validation

Run the full validation gate before opening a pull request:

```sh
just validate
```

The pull request records the implemented resolution, deviations from the
Issue, tradeoffs, and the verification actually run. Partial work uses
`Refs #N`; a pull request closes an Issue only when it resolves it fully.
