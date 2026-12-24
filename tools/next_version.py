#!/usr/bin/env python3
"""Prints the version tag for the current commit, e.g. v0.2.0.

The Conventional Commits since the last vX.Y.Z tag decide what changes:

  breaking change ("feat!: ..." or a "BREAKING CHANGE:" footer)  major
  feat                                                           minor
  anything else                                                  patch

Before 1.0.0 a breaking change only raises the minor version. The first version
is v0.1.0, and a commit that already has a version keeps it.
"""
import re
import subprocess

FIRST = "v0.1.0"
TAG = re.compile(r"v(\d+)\.(\d+)\.(\d+)")


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def latest(tags):
    """Returns the highest version among the tags as a tuple, or None."""
    found = [TAG.fullmatch(t) for t in tags]
    return max((tuple(map(int, m.groups())) for m in found if m), default=None)


def bump(version, messages):
    major, minor, patch = version
    breaking = any(re.match(r"\w+(\([^)]*\))?!:", m) or
                   re.search(r"^BREAKING[ -]CHANGE:", m, re.M) for m in messages)
    feature = any(re.match(r"feat(\([^)]*\))?:", m) for m in messages)
    if breaking and major:
        return major + 1, 0, 0
    if breaking or feature:
        return major, minor + 1, 0
    return major, minor, patch + 1


def next_version():
    here = latest(git("tag", "--points-at", "HEAD").split())
    if here:
        return "v%d.%d.%d" % here
    last = latest(git("tag", "--merged", "HEAD").split())
    if not last:
        return FIRST
    log = git("log", "--format=%B%x00", "v%d.%d.%d..HEAD" % last)
    return "v%d.%d.%d" % bump(last, [m.strip() for m in log.split("\0") if m.strip()])


if __name__ == "__main__":
    print(next_version())
