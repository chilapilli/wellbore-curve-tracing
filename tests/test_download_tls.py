"""download.py must verify TLS against a CA bundle that exists.

On this machine ssl.get_default_verify_paths().cafile is None, so every https request to Kaggle failed with
"certificate verify failed: unable to get local issuer certificate" -- instantly, and before authentication, which
made it look like a rejected token. Verification must stay ON; the fix is to give it certifi's bundle.
"""
import importlib.util
import os
import ssl

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("download", os.path.join(HERE, "..", "scripts", "download.py"))
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)


def test_the_context_actually_trusts_some_certificate_authorities():
    ctx = dl.ssl_context()
    assert isinstance(ctx, ssl.SSLContext)
    assert len(ctx.get_ca_certs()) > 0, "a context with no CA cannot verify anything: every fetch would fail"


def test_verification_is_not_disabled():
    """Turning verification off would 'fix' the symptom by removing the protection. It must never be the fix."""
    ctx = dl.ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED, "certificates must still be checked"
    assert ctx.check_hostname is True, "the hostname must still be checked"
