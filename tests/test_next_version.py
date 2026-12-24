import subprocess

import next_version
import pytest


@pytest.mark.parametrize("version,messages,expected", [
    ((0, 1, 0), ["fix: a"], (0, 1, 1)),
    ((0, 1, 3), ["docs: a", "ci: b"], (0, 1, 4)),
    ((0, 1, 3), ["fix: a", "feat: b (#4)"], (0, 2, 0)),
    ((1, 2, 3), ["feat(ui): a"], (1, 3, 0)),
    ((1, 2, 3), ["refactor!: a"], (2, 0, 0)),
    ((1, 2, 3), ["fix: a\n\nBREAKING CHANGE: new file format"], (2, 0, 0)),
    ((0, 2, 3), ["feat(engine)!: a"], (0, 3, 0)),
    ((0, 1, 0), ["fix: mention feat: in the text"], (0, 1, 1)),
])
def test_bump(version, messages, expected):
    assert next_version.bump(version, messages) == expected


def test_follows_the_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
                        "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)

    def commit(message):
        git("commit", "--allow-empty", "-m", message)
        return next_version.next_version()
    git("init")
    assert commit("feat: start") == "v0.1.0"
    git("tag", "v0.1.0")
    assert next_version.next_version() == "v0.1.0"
    assert commit("fix: a") == "v0.1.1"
    assert commit("feat: b") == "v0.2.0"
    git("tag", "v0.2.0")
    git("tag", "not-a-version")
    assert commit("docs: c") == "v0.2.1"
    git("tag", "v0.10.0")
    assert commit("fix: d") == "v0.10.1"
