# Viewer notes

Notes typed in the error viewer (`python -m viewer`, see [../VIEWER.md](../VIEWER.md)). One file per person:
`<git config user.name>.csv`.

* **The viewer writes only your own file.** Never edit someone else's: that is what keeps `git pull` free of
  conflicts on notes.
* **Commit yours to share them.** The viewer shows how many of your notes are not committed yet, and the command:
  `git add "docs/viewer-notes/$(git config user.name).csv" && git commit -m "Viewer notes ($(git config user.name))" && git push`
  (spelled out in [../VIEWER.md](../VIEWER.md#notes)).
* **Everyone's notes show in the viewer** after a `git pull`, each with its author.

Columns: `set` (b12 or test), `well`, `version`, `key` (an error card `gt:<curve>:<window row>` /
`pred:<curve>:<window row>`, or a point `pt:<row>:<column>`), `y0`, `y1`, `x`, `type`, `note`, `updated`.
