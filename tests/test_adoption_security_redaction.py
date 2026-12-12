"""adoption.security.redaction: realistic leaks are removed, output is idempotent, nothing ever raises."""

from __future__ import annotations

import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from adoption.security.redaction import redact_error, redact_mapping, redact_path

JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk"
HEX = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
B64 = "QUtJQXNlY3JldEtleU1hdGVyaWFsMTIzNDU2Nzg5MGFiY2RlZg"

# (text, substrings that must NOT survive)
LEAKS = [
    ("open failed: C:\\Users\\alice\\OneDrive\\worldstore\\adoption-proposals\\t1\\w1\\adp_1.json", ["alice", "OneDrive", "C:\\"]),
    ("cannot read C:/Users/bob/secrets.txt now", ["bob", "secrets.txt"]),
    ("share \\\\fileserver\\share\\tenant-x\\data.bin unreachable", ["fileserver", "tenant-x"]),
    ("FileNotFoundError: /home/runner/work/app/worldstore/adoption-proposals/acme/wld_9/adp_ab.json", ["runner", "acme", "/home"]),
    ("error in /var/lib/reality/a/b/c.py line 3", ["/var/lib", "reality"]),
    ("loading /tmp/upload-4f2.bin failed", ["upload-4f2"]),
    ("relative adoption-proposals/tenant-evil/wld_77/adp_1.json missing", ["tenant-evil", "wld_77"]),
    ("Authorization: Bearer abc123.def456-ghi789_jkl", ["abc123", "def456"]),
    ("header bearer   tok_ABCDEF0123456789", ["tok_ABCDEF"]),
    (f"bad token {JWT}", [JWT[:20], "dBjftJeZ"]),
    ("session v2:tenant-b:carol:editor:1:2:reality-engine:reality-engine-api:abcdef0123456789abcdef", ["tenant-b", "carol"]),
    ("share sh1:wld_1:share_9:0:abcdefabcdefabcdefabcdefabcdefab", ["share_9"]),
    ("sk-live_4eC39HqLyjWDarjtT1zdp7dc failed", ["4eC39Hq"]),
    ("key sk-proj-AbCdEfGhIjKlMnOpQrStUv", ["AbCdEfGh"]),
    ("aws AKIAIOSFODNN7EXAMPLE leaked", ["AKIAIOSFODNN7"]),
    ("gh ghp_abcdefghijklmnopqrstuvwxyz0123456789", ["ghp_abcdef"]),
    ("api_key=supersecretvalue123 rejected", ["supersecretvalue123"]),
    ("password: hunter2hunter2", ["hunter2"]),
    ("API-KEY = abc", ["= abc"]),
    ("contact alice.smith+x@example-corp.co.uk for access", ["alice", "example-corp"]),
    ("tenant_id=tenant-victim-9 not allowed", ["tenant-victim-9"]),
    ("Tenant: acme-corp denied", ["acme-corp"]),
    ("team='Globex' user=jdoe", ["Globex", "jdoe"]),
    (f"digest {HEX}", [HEX[:16]]),
    (f"blob {B64}", [B64[:20]]),
]


@pytest.mark.parametrize("text,gone", LEAKS, ids=[t[:30] for t, _ in LEAKS])
def test_realistic_leaks_removed(text, gone):
    out = redact_error(text)
    for g in gone:
        assert g not in out, (g, out)
    assert redact_error(out) == out


def test_extra_literals_scrub_known_foreign_ids():
    out = redact_error("world wld_123456 of tenant-foreign-1 vs tenant-foreign-1", extra_literals=["tenant-foreign-1", "ab", "SECRET", 5, None])
    assert "foreign" not in out and "wld_123456" in out and "world" in out
    assert redact_error(out, extra_literals=["tenant-foreign-1", "SECRET"]) == out
    assert redact_error("x", extra_literals=5) == "x"  # not iterable: ignored, never raises


def test_ordinary_text_is_left_alone():
    s = "Adoption 'adp_0123456789ab' is stale: parent wld_ab12cd34ef56 moved to version v7 (HTTP 409)"
    assert redact_error(s) == s
    assert redact_error("POST /api/worlds/x") == "POST /api/worlds/x"


def test_inputs_of_every_type():
    assert redact_error(None) == ""
    assert redact_error(b"token=abc\xff") == "token=[REDACTED]"
    assert "\ufffd" in redact_error(b"\xff\xfe") and redact_error(bytearray(b"hi")) == "hi"
    assert redact_error(ValueError("failed at /home/u/x.py")) == "failed at [PATH]"
    assert redact_error(12345) == "12345"

    class Bad:
        def __str__(self):
            raise RuntimeError("no")

    assert redact_error(Bad()) == "[REDACTED]"


def test_redact_path():
    assert redact_path("C:\\Users\\alice\\worldstore\\adp_1.json") == "[PATH]/adp_1.json"
    assert redact_path("/home/alice/x/../../etc/passwd") == "[PATH]/passwd"
    assert redact_path("..\\..\\secret dir\\k") == "[PATH]/k"
    assert redact_path("/a/b/token=zzz") == "[PATH]"  # last component is not safe
    assert redact_path("plain.txt") == "plain.txt"
    assert redact_path(None) == "" and redact_path(b"/x/y") == "[PATH]/y"
    p = redact_path("/var/x/home")
    assert redact_path(p) == p


def test_redact_mapping_nested_and_idempotent():
    secret = "tenant-foreign-1"
    d = {
        "detail": "failed at C:\\Users\\bob\\x.py for alice@example.com",
        "password": "hunter2", "Api_Key": {"nested": 1}, "auth": {"token": "abc", "ok": 3},
        "items": [("a", "Bearer zzz.yyy"), {"deep": ["/home/q/r"]}], "n": 7, "f": 1.5, "b": True, "none": None,
        5: b"bytes /home/x/y", ("t",): "x",
    }
    out = redact_mapping(d, extra_literals=[secret])
    flat = repr(out)
    for gone in ("bob", "alice", "hunter2", "zzz", "/home/q", "nested"):
        assert gone not in flat, gone
    assert out["password"] == "[REDACTED]" and out["Api_Key"] == "[REDACTED]" and out["auth"] == {"token": "[REDACTED]", "ok": 3}
    assert out["n"] == 7 and out["f"] == 1.5 and out["b"] is True and out["none"] is None
    assert redact_mapping(out, extra_literals=[secret]) == out


def test_redact_mapping_cycles_depth_and_weird_objects():
    a: dict = {"x": 1}
    a["self"] = a
    out = redact_mapping(a)
    assert out["self"] == "[REDACTED]" and out["x"] == 1
    deep: object = "leaf /home/x/y"
    for _ in range(50):
        deep = [deep]
    assert "[REDACTED]" in repr(redact_mapping(deep))

    class Bad:
        def __str__(self):
            raise RuntimeError("no")

    assert redact_mapping({"o": Bad(), "s": {3, 1, 2}})["s"] == [1, 2, 3]
    assert redact_mapping({"o": Bad()})["o"] == "[REDACTED]"
    assert redact_mapping([1, "a@b.co"]) == [1, "[EMAIL]"]


def _check_total(value) -> None:
    out = redact_error(value)
    assert isinstance(out, str)
    assert redact_error(out) == out, repr(value)


def test_corpus_idempotent():
    for text, _ in LEAKS:
        _check_total(text)


@settings(max_examples=500, deadline=None)
@given(st.one_of(st.text(), st.binary(), st.integers(), st.none(), st.floats(), st.lists(st.text())))
def test_fuzz_hypothesis_never_raises_and_is_idempotent(value):
    _check_total(value)
    redact_mapping({"k": value, "nested": [value, {"v": value}]})
    redact_path(value)


_ALPHABET = "abcXYZ019 /\\:._-=@[]'\"~%+#\u00e9\u0430\n\t"
_FRAGMENTS = ["Bearer ", "eyJ", "token=", "C:\\", "/home/", "/var/", "tenant=", "@x.io", "sk-", "adoption-proposals/", "\\\\", "v2:", "password:", HEX, B64, "[ID]", "[PATH]", "[REDACTED]"]


def test_seeded_random_strings_and_bytes():
    rng = random.Random(1234)
    for _ in range(3000):
        parts = [rng.choice(_FRAGMENTS) if rng.random() < 0.4 else "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, 12))) for _ in range(rng.randint(0, 12))]
        _check_total("".join(parts))
        _check_total(bytes(rng.randrange(256) for _ in range(rng.randint(0, 64))))
