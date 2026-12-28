"""The self-reading loop's parts that need no llama.cpp build or model.

The lens itself is checked at run time, on every model, by
`Engine._check_head`: it refuses when it disagrees with the model's output.
"""
from types import SimpleNamespace

import numpy as np
from scipy.linalg import hadamard

from experiments import self_reading as sr
from models.llamacpp import Readout
from trajectory import StateTrajectory


def test_hadamard_matches_the_normalised_sylvester_matrix():
    r = Readout.__new__(Readout)
    r.block = 16
    x = np.random.default_rng(0).normal(size=(3, 32)).astype(np.float32)
    want = np.einsum("ij,nbj->nbi", hadamard(16) / 4, x.reshape(3, 2, 16)).reshape(3, 32)
    np.testing.assert_allclose(r._hadamard(x), want, atol=1e-5)


def test_window_stops_before_the_call():
    pieces = [b"nine", b" is", b" less", b".\n", b"<tool_call>", b"x"]
    text = b"".join(pieces)
    call = text.index(b"<tool_call>")
    assert sr.before(pieces, call) == 4
    assert sr.before(pieces, len(text[:call].rstrip())) == 3


def test_requested_reads_both_call_formats():
    assert sr.requested(b"<parameter=tokens>\n10\n</parameter>") == 10
    assert sr.requested(b'{"arguments": {"tokens": 24}}') == 24
    assert sr.requested(b"<function=read_trajectory></function>") == 32


def _engine(T=20, L=8):
    rng = np.random.default_rng(1)

    def trajectory(start, stop, layers, top_k):
        n = stop - start
        top = [[[("late" if l < 8 and t % 2 else f"w{t}", 0.5)] for t in range(n)]
               for l in layers]
        return StateTrajectory(
            hidden=rng.normal(size=(len(layers), n, 4)).astype(np.float32),
            tokens=[f"<{t}>" for t in range(start, stop)], topk=top,
            entropy=np.tile(np.arange(n, dtype=np.float32), (len(layers), 1)))

    return SimpleNamespace(L=L, ids=list(range(T)), trajectory=trajectory)


def test_report_measures_the_window_and_the_settling_block():
    body, log = sr.report(_engine(), 10, end=15)
    assert log["tokens"] == [f"<{t}>" for t in range(5, 15)]
    assert log["settled"] == [4, 8] * 5     # layers read are 4 and 8
    assert not log["sham"] and "np.str_" not in body
    assert body.splitlines()[-1].startswith("...<9><10><11><12><13><14> | 9.00 | 8")


def test_window_stays_inside_this_reply():
    _, log = sr.report(_engine(), 64, end=15, first=12)
    assert log["tokens"] == ["<12>", "<13>", "<14>"]
    body, log = sr.report(_engine(), 32, end=12, first=12)
    assert log == {"n": 0} and body.startswith("Nothing to measure")


def test_sham_moves_readings_and_changes_nothing_else():
    real, a = sr.report(_engine(), 12, end=20)
    sham, b = sr.report(_engine(), 12, end=20, rng=np.random.default_rng(0))
    assert real != sham and b["sham"]
    assert real.splitlines()[0] == sham.splitlines()[0]
    assert a["entropy"] == b["entropy"]      # the log keeps the true ones
    values = lambda s: sorted(line.split(" | ")[1] for line in s.splitlines()[2:])
    assert values(real) == values(sham)
