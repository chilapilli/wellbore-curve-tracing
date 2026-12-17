import http.client
import json
import os
import threading

import pandas as pd
import pytest

from viewer import server as S
from viewer import versions as V

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE_SUB = os.path.join(ROOT, "outputs", "analysis", "base_repro", "submission_val.csv")


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("srv")
    mp = pytest.MonkeyPatch()
    mp.setenv("ROGII_VIEWER_DIR", str(tmp / "viewer"))
    mp.setenv("ROGII_NOTES_DIR", str(tmp / "notes"))
    rows = pd.read_csv(BASE_SUB, dtype={"id": str}).head(1)
    test_id = V.read_ids(V.TEST_LIST)[0]
    rows = pd.concat([rows, pd.DataFrame({"id": [test_id], "curves": ["[[[10,10],[10,500]]]"]})])
    rows.to_csv(tmp / "sub.csv", index=False)
    V.import_curves("v", str(tmp / "sub.csv"))
    V.score_version("v")
    server = S.make_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield {"port": server.server_address[1], "b12": rows.id.iloc[0], "test": test_id}
    server.shutdown()
    mp.undo()


def req(srv, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", srv["port"], timeout=30)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def jget(srv, path):
    st, data = req(srv, "GET", path)
    return st, json.loads(data) if data else None


def test_meta_has_both_sets_and_banner(srv):
    st, meta = jget(srv, "/api/meta")
    assert st == 200
    assert len(meta["sets"]["b12"]) >= 84 and len(meta["sets"]["test"]) == 150
    assert meta["test_banner"] == ("TEST WELLS: no gt (ground truth). There is no score and no error list here, only "
                                   "the model's output. Pick the error type yourself when you write a note.")
    assert meta["test_score_text"] == "not scored (no gt)"
    assert [v["name"] for v in meta["versions"]] == ["v"]


def test_meta_lists_each_versions_wells(srv):
    # the page marks wells a version has no curves for ("no curves yet"), so meta must say which wells it has
    st, meta = jget(srv, "/api/meta")
    v = meta["versions"][0]
    assert v["well_ids"] == {"b12": [srv["b12"]], "test": [srv["test"]]}


def test_post_requires_json_and_origin(srv):
    host = f"127.0.0.1:{srv['port']}"
    st, _ = req(srv, "POST", "/api/notes", "a=1", {"Content-Type": "application/x-www-form-urlencoded"})
    assert st == 403
    st, _ = req(srv, "POST", "/api/notes", "{}", {"Content-Type": "application/json", "Origin": "http://evil",
                                                  "Host": host})
    assert st == 403


def test_errors_refused_for_test(srv):
    st, body = jget(srv, f"/api/errors?version=v&id={srv['test']}")
    assert st == 400 and body["error"] == "test wells have no gt"


def test_errors_for_b12(srv):
    st, body = jget(srv, f"/api/errors?version=v&id={srv['b12']}")
    assert st == 200 and len(body["windows"]) > 0
    assert all(c["id"] == srv["b12"] and c["card"].startswith(f"{srv['b12']}/") for c in body["cards"])


def test_unknown_well_404(srv):
    assert req(srv, "GET", "/tile/b12/../../etc/scan/0/0_0.png")[0] == 404
    assert req(srv, "GET", "/tile/b12/zzzzzzzz/scan/0/0_0.png")[0] == 404


def test_note_set_mismatch_400(srv):
    host = f"127.0.0.1:{srv['port']}"
    note = dict(set="b12", well=srv["test"], version="v", key="pt:1:1", y0=1, y1=1, x=1, type="note", note="x")
    st, _ = req(srv, "POST", "/api/notes", json.dumps(note), {"Content-Type": "application/json",
                                                              "Origin": f"http://{host}", "Host": host})
    assert st == 400


def test_curves_missing_well(srv):
    other = [w for w in V.well_sets()["b12"] if w != srv["b12"]][0]
    st, body = jget(srv, f"/api/curves?version=v&id={other}")
    assert st == 404 and body["error"] == "not predicted yet"


def test_rejects_foreign_host(srv):
    # DNS rebinding: a page on another domain that resolves to 127.0.0.1 sends a matching Origin and Host
    evil = f"evil.example:{srv['port']}"
    st, _ = req(srv, "GET", "/api/meta", headers={"Host": evil})
    assert st == 403
    body = json.dumps({"set": "b12", "well": srv["b12"], "version": "v", "key": "pt:1:1", "y0": 1, "y1": 1,
                       "type": "note", "note": "x"})
    st, _ = req(srv, "POST", "/api/notes", body, {"Host": evil, "Origin": f"http://{evil}",
                                                  "Content-Type": "application/json"})
    assert st == 403
    st, _ = req(srv, "GET", "/api/meta", headers={"Host": f"localhost:{srv['port']}"})
    assert st == 200


def test_curves_rejects_path_in_id(srv):
    st, _ = req(srv, "GET", "/api/curves?version=v&id=../scores")   # the version's scores.json
    assert st == 404


def test_job_passes_the_note_on():
    argv = S.job_argv({"kind": "curves", "curves": "a.csv", "note": "Kaggle run 12"})
    assert argv[-2:] == ["--note", "Kaggle run 12"]


def test_share_route_guarded_and_wired(srv, monkeypatch):
    # the real share() commits and pushes: swap it for a stand-in so this test never touches the repo
    host = f"127.0.0.1:{srv['port']}"
    calls = []
    monkeypatch.setattr(S.N, "share", lambda: calls.append(1) or (True, "pushed your notes (x.csv)"))
    st, _ = req(srv, "POST", "/api/notes/share", "{}", {"Content-Type": "application/json", "Origin": "http://evil",
                                                        "Host": host})
    assert st == 403 and calls == []
    st, data = req(srv, "POST", "/api/notes/share", "{}", {"Content-Type": "application/json",
                                                           "Origin": f"http://{host}", "Host": host})
    assert st == 200 and json.loads(data) == {"ok": True, "message": "pushed your notes (x.csv)"} and calls == [1]
    st, body = jget(srv, "/api/notes")
    assert st == 200 and "unpushed" in body and body["file"].endswith(".csv")
