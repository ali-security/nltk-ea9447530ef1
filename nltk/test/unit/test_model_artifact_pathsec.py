# Natural Language Toolkit: model import/export path sandbox tests
#
# Copyright (C) 2001-2026 NLTK Project
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT

"""Exploit regression tests for GHSA-8mgp-746c-j5xp (CWE-22 / CWE-59 / CWE-73).

NLTK's model import and export functions opened caller-supplied paths with the
builtin ``open()``, so with ``pathsec.ENFORCE`` on they still read and overwrote
files outside every allowed data root:

* ``TransitionParser.train`` / ``TransitionParser.parse``
* ``AveragedPerceptron.save`` / ``AveragedPerceptron.load``
* ``PerceptronTagger.save_to_json`` (and ``load_from_json``, which also widened
  ``nltk.data.path`` to authorize whatever directory it was handed)
* ``save_maxent_params`` (see ``test_maxent_ne_save_security.py``)

plus the ``validate_path`` bypasses the same advisory closes: an ``http://..``
scheme prefix, a whitespace-only path, an empty-path ``file://`` URL, and a NUL
traversal approved by the ZIP fallback. Each test fires the attack and asserts
it is refused AND that nothing escaped; on the unpatched code each one leaks.

The sandbox fixtures (``sandbox`` / ``restricted_sandbox`` / ``pathsec_sandbox``)
live in ``nltk/test/unit/conftest.py``; the "outside" directory is under
``$HOME``, never a temp dir, because a private temp dir is itself an allowed root
on macOS.
"""

import inspect
import json
import os
import pickle
import re

import pytest

import nltk.data
import nltk.pathsec as pathsec

_POSIX = os.name == "posix"


def _tagger():
    from nltk.tag.perceptron import PerceptronTagger

    tagger = PerceptronTagger(load=False)
    tagger.model.weights = {"f": {"NN": 1.0}}
    tagger.tagdict = {"the": "DT"}
    tagger.classes = {"NN", "DT"}
    return tagger


def _authorized_roots():
    return [os.path.realpath(str(p)) for p in nltk.data.path if isinstance(p, str)]


_GOLD = """
Economic  JJ     2      ATT
news  NN     3       SBJ
has       VBD       0       ROOT
little      JJ      5       ATT
effect   NN     3       OBJ
on     IN      5       ATT
financial       JJ       8       ATT
markets    NNS      6       PC
.    .      3       PU
"""


class _ReachedLoader(Exception):
    """Raised in place of the unpickler, so a test can see the read happened."""


# --- TransitionParser.parse / TransitionParser.train ------------------------


def test_transitionparser_parse_refuses_an_outside_model(sandbox, monkeypatch):
    """parse() must refuse an out-of-sandbox model path before reading it."""
    import nltk.parse.transitionparser as tp
    from nltk.parse import DependencyGraph

    planted = sandbox / "planted.model"
    planted.write_bytes(pickle.dumps({"weights": [1, 2, 3]}))

    def _reached(f, **kwargs):
        raise _ReachedLoader(f.read())

    monkeypatch.setattr(tp, "allowlisted_pickle_load", _reached)
    parser = tp.TransitionParser(tp.TransitionParser.ARC_STANDARD)
    with pytest.raises(PermissionError):
        parser.parse([DependencyGraph("a\tNN\t0\tROOT\n")], str(planted))


def test_transitionparser_train_refuses_an_outside_destination(sandbox):
    """train() must not write the pickled model outside the sandbox."""
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from nltk.parse import DependencyGraph
    from nltk.parse.transitionparser import TransitionParser

    target = sandbox / "trained.model"
    parser = TransitionParser(TransitionParser.ARC_STANDARD)
    with pytest.raises(PermissionError):
        parser.train([DependencyGraph(_GOLD)], str(target), verbose=False)
    assert not target.exists(), "the model was written outside the sandbox"


def test_transitionparser_round_trip_inside_the_root(restricted_sandbox):
    """Over-block control: an in-root model still trains and loads."""
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from nltk.parse import DependencyGraph
    from nltk.parse.transitionparser import TransitionParser

    model = os.path.join(restricted_sandbox, "tp.model")
    gold = DependencyGraph(_GOLD)
    parser = TransitionParser(TransitionParser.ARC_STANDARD)
    parser.train([gold], model, verbose=False)
    assert len(parser.parse([gold], model)) == 1


# --- AveragedPerceptron.save / AveragedPerceptron.load ----------------------


def test_averaged_perceptron_save_refuses_an_outside_path(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    target = sandbox / "weights.json"
    with pytest.raises(PermissionError):
        AveragedPerceptron({"f": {"NN": 1.0}}).save(str(target))
    assert not target.exists(), "weights were written outside the sandbox"


def test_averaged_perceptron_load_refuses_an_outside_path(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    planted = sandbox / "planted.json"
    planted.write_text('{"f": {"NN": 1.0}}', encoding="utf-8")
    ap = AveragedPerceptron()
    with pytest.raises(PermissionError):
        ap.load(str(planted))
    assert ap.weights == {}, "an outside model was read back"


def test_averaged_perceptron_round_trip_inside_the_root(restricted_sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    target = os.path.join(restricted_sandbox, "weights.json")
    AveragedPerceptron({"f": {"NN": 1.0}}).save(target)
    ap = AveragedPerceptron()
    ap.load(target)
    assert ap.weights == {"f": {"NN": 1.0}}


# --- PerceptronTagger.save_to_json / load_from_json -------------------------


def test_save_to_json_refuses_an_outside_loc(sandbox):
    victim = sandbox / "model_dir"
    with pytest.raises(PermissionError):
        _tagger().save_to_json(lang="eng", loc=str(victim))
    assert not victim.exists(), "save_to_json created a directory outside"


def test_train_save_loc_refuses_an_outside_loc(sandbox):
    from nltk.tag.perceptron import PerceptronTagger

    victim = sandbox / "trained"
    with pytest.raises(PermissionError):
        PerceptronTagger(load=False).train(
            [[("today", "NN"), ("is", "VBZ")]], save_loc=str(victim), nr_iter=1
        )
    assert not victim.exists()


def test_assigned_save_dir_is_still_validated(sandbox):
    """save_dir stays assignable, but an outside value is refused on save."""
    tagger = _tagger()
    tagger.save_dir = str(sandbox / "assigned")
    with pytest.raises(PermissionError):
        tagger.save_to_json(lang="eng")
    assert not (sandbox / "assigned").exists()


@pytest.mark.parametrize("as_path", [False, True], ids=["str", "pathlib"])
def test_load_from_json_does_not_widen_the_sandbox(pathsec_sandbox, as_path):
    """A caller-supplied model dir must never be added to nltk.data.path.

    The old loader appended any *private* directory it was handed (the outside
    dir here is a user-owned 0700 directory, exactly what it trusted), which
    disarmed validate_path for the whole process and read the planted model.
    """
    from nltk.tag.perceptron import PerceptronTagger

    root, outside = pathsec_sandbox
    names = PerceptronTagger(load=False).param_files("eng")
    payloads = ({"f": {"VB": 9.0}}, {"evil": "VB"}, ["VB"])
    for name, payload in zip(names, payloads):
        (outside / name).write_text(json.dumps(payload), encoding="utf-8")

    loc = outside if as_path else str(outside)
    with pytest.raises(PermissionError):
        PerceptronTagger(load=True, lang="eng", loc=loc)

    real = os.path.realpath(str(outside))
    assert real not in _authorized_roots(), "the sandbox was widened"
    with pytest.raises(PermissionError):
        pathsec.validate_path(os.path.join(real, "anything"), context="probe")


def test_default_save_dir_is_inside_a_data_root(restricted_sandbox):
    """The default trained-model dir is allocated inside an allowed root, so a
    save and reload need no sandbox widening at all."""
    from nltk.data import FileSystemPathPointer
    from nltk.tag.perceptron import PerceptronTagger

    before = list(nltk.data.path)
    tagger = _tagger()
    save_dir = tagger.save_dir
    real = os.path.realpath(save_dir)
    root = os.path.realpath(restricted_sandbox)
    assert real.startswith(root + os.sep), f"{save_dir} is outside the data root"
    pathsec.validate_path(save_dir, context="probe")
    if _POSIX:
        assert (os.stat(real).st_mode & 0o077) == 0, "staging dir is not private"

    tagger.save_to_json(lang="eng")
    back = PerceptronTagger(load=False)
    back.load_from_json("eng", FileSystemPathPointer(save_dir))
    assert back.tagdict == {"the": "DT"}
    assert list(nltk.data.path) == before, "nltk.data.path was modified"


@pytest.mark.parametrize("lang", ["../evil", "..", "a/b", "a\\b", "x\x00", "   "])
def test_save_to_json_refuses_a_path_shaped_lang(pathsec_sandbox, lang):
    root, outside = pathsec_sandbox
    with pytest.raises(ValueError):
        _tagger().save_to_json(lang=lang, loc=str(root / "mdir"))
    assert not list(outside.iterdir())


def test_lang_traversal_relative_to_the_pinned_dir_is_refused(pathsec_sandbox):
    """``lang`` is interpolated into a filename opened relative to the pinned
    directory descriptor; a ``..`` inside it walked out of that directory."""
    root, outside = pathsec_sandbox
    loc = root / "mdir"
    loc.mkdir(mode=0o700)
    sub = loc / "averaged_perceptron_tagger_sub"
    sub.mkdir(mode=0o700)
    rel = os.path.relpath(os.path.realpath(str(outside)), os.path.realpath(str(sub)))
    lang = "sub/" + rel.replace(os.sep, "/") + "/TRAVERSED"
    with pytest.raises(ValueError):
        _tagger().save_to_json(lang=lang, loc=str(loc))
    assert not list(outside.iterdir()), "a path-shaped lang escaped the sandbox"


@pytest.mark.parametrize("tagger_name", ["seed/../../evil", "../../evil", "a\\b"])
def test_tagger_name_is_guarded_like_lang(pathsec_sandbox, tagger_name):
    root, outside = pathsec_sandbox
    tagger = _tagger()
    tagger.TAGGER_NAME = tagger_name
    with pytest.raises(ValueError):
        tagger.save_to_json(lang="eng", loc=str(root / "mdir"))
    assert not list(outside.iterdir())


def test_param_files_is_the_name_chokepoint():
    from nltk.tag.perceptron import PerceptronTagger

    tagger = PerceptronTagger(load=False)
    with pytest.raises(ValueError):
        tagger.param_files("../evil")
    assert list(tagger.param_files("eng")) == [
        "averaged_perceptron_tagger_eng.weights.json",
        "averaged_perceptron_tagger_eng.tagdict.json",
        "averaged_perceptron_tagger_eng.classes.json",
    ]


@pytest.mark.parametrize("lang", ["eng", "rus", "en-GB", "zh_TW"])
def test_ordinary_language_codes_still_round_trip(pathsec_sandbox, lang):
    """Over-block control: a real language code is a plain filename component."""
    from nltk.tag.perceptron import PerceptronTagger

    root, outside = pathsec_sandbox
    loc = root / "mdir"
    _tagger().save_to_json(lang=lang, loc=str(loc))
    reloaded = PerceptronTagger(load=False)
    reloaded.load_from_json(lang, str(loc))
    assert reloaded.classes == {"NN", "DT"}
    assert not list(outside.iterdir())


@pytest.mark.parametrize(
    "url",
    ["file://pwned", "FILE://Pwned", "file:", "file:///etc/passwd", "http://e.x/m"],
)
def test_url_shaped_model_paths_never_write_into_the_cwd(pathsec_sandbox, url):
    """``urlparse("file://pwned")`` has an EMPTY path, so validate_path found
    nothing to check while save_to_json created ``./file:/pwned`` in the CWD."""
    from nltk.tag.perceptron import AveragedPerceptron

    root, outside = pathsec_sandbox
    workdir = outside / "cwd"
    workdir.mkdir()
    os.chdir(workdir)

    with pytest.raises((PermissionError, ValueError)):
        _tagger().save_to_json(lang="eng", loc=url)
    with pytest.raises((PermissionError, ValueError)):
        AveragedPerceptron({"f": {"NN": 1.0}}).save(url)
    with pytest.raises((PermissionError, ValueError)):
        AveragedPerceptron().load(url)
    assert not list(workdir.iterdir()), f"{url} wrote into the working directory"


@pytest.mark.skipif(not _POSIX, reason="hardlinks to a model name are POSIX here")
def test_save_to_json_never_writes_through_a_planted_hardlink(pathsec_sandbox):
    """A hardlink planted at a model filename names an outside inode; opening it
    with O_TRUNC overwrote that file, since O_NOFOLLOW only stops symlinks."""
    root, outside = pathsec_sandbox
    victim = outside / "victim"
    victim.write_text("ORIGINAL", encoding="utf-8")
    loc = root / "mdir"
    loc.mkdir(mode=0o700)
    try:
        os.link(str(victim), str(loc / "averaged_perceptron_tagger_eng.weights.json"))
    except OSError:
        pytest.skip("cross-directory hardlinks are not permitted here")
    with pytest.raises(PermissionError):
        _tagger().save_to_json(lang="eng", loc=str(loc))
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"


@pytest.mark.skipif(not _POSIX, reason="the pinned directory descriptor is POSIX-only")
def test_pinned_model_dir_descriptor_is_revalidated(pathsec_sandbox, monkeypatch):
    """The containment check on ``loc`` runs before the directory is opened, so
    the descriptor's own real path is validated too."""
    import nltk.tag.perceptron as perceptron

    root, outside = pathsec_sandbox
    victim = outside / "swapped"
    victim.mkdir(mode=0o700)

    fd = perceptron._open_private_model_dir(str(root / "modeldir2"))
    try:
        assert os.fstat(fd).st_mode & 0o777 == 0o700
    finally:
        os.close(fd)

    monkeypatch.setattr(perceptron, "_fd_realpath", lambda fd: str(victim))
    with pytest.raises(PermissionError):
        perceptron._open_private_model_dir(str(root / "modeldir"))


def test_sandbox_widening_primitive_is_gone():
    import nltk.tag.perceptron as perceptron

    assert not hasattr(perceptron, "_authorize_private_dir")
    source = inspect.getsource(perceptron)
    assert "nltk.data.path.append" not in source
    assert "_ALLOWED_ROOTS_CACHE" not in source


def test_perceptron_module_has_no_bare_open():
    import nltk.tag.perceptron as perceptron

    source = inspect.getsource(perceptron)
    bare = [
        line.strip()
        for line in source.splitlines()
        if re.search(r"(?<![\w.])open\(", line)
        and "pathsec_open" not in line
        and "os.open" not in line
        and not line.strip().startswith("#")
    ]
    assert bare == [], f"unexpected bare open(): {bare}"


# --- CRFTagger model paths --------------------------------------------------


def test_crf_set_model_file_refuses_an_outside_path(sandbox):
    """Reached without pycrfsuite: the guard runs before ``self._tagger.open``."""
    from nltk.tag.crf import CRFTagger

    target = sandbox / "model.crf.tagger"
    target.write_text("stub", encoding="utf-8")
    ct = object.__new__(CRFTagger)
    with pytest.raises(PermissionError):
        ct.set_model_file(str(target))


def test_crf_train_refuses_an_outside_path(sandbox):
    pytest.importorskip("pycrfsuite")
    from nltk.tag.crf import CRFTagger

    target = sandbox / "trained.crf.tagger"
    with pytest.raises(PermissionError):
        CRFTagger().train([[("dog", "Noun"), ("runs", "Verb")]], str(target))
    assert not target.exists()


# --- pathsec.validate_path bypasses ----------------------------------------


@pytest.mark.parametrize(
    "evil",
    [
        "http://../../../../etc/passwd",
        "HTTPS://../../etc/passwd",
        "  ftp://../../etc/passwd",
        "file://evil",
        "file:///etc/passwd?x",
    ],
)
def test_validate_path_refuses_url_shaped_traversal(restricted_sandbox, evil):
    with pytest.raises(PermissionError):
        pathsec.validate_path(evil, context="probe")


@pytest.mark.skipif(not _POSIX, reason="'http:' is not a legal directory name on Windows")
def test_pathsec_open_refuses_a_scheme_prefixed_traversal(pathsec_sandbox):
    """``http://..`` is the directory ``http:`` then ``..`` to the kernel; the
    old early return let pathsec.open write through it."""
    root, outside = pathsec_sandbox
    os.chdir(str(root))
    os.mkdir("http:")
    rel = os.path.relpath(str(outside), str(root / "http:"))
    target = "http://" + rel.replace(os.sep, "/") + "/pwned.txt"
    with pytest.raises(PermissionError):
        with pathsec.open(target, "w", context="probe") as handle:
            handle.write("PWNED")
    assert not (outside / "pwned.txt").exists()


def test_validate_path_no_longer_waves_through_a_blank_path(restricted_sandbox):
    for blank in ("   ", "\t", "\n", " \t "):
        with pytest.raises(PermissionError):
            pathsec.validate_path(blank, context="probe")
    # the genuinely empty path stays a no-op: nothing can open it
    pathsec.validate_path("", context="probe")
    pathsec.validate_path(None, context="probe")


def test_zip_fallback_does_not_approve_a_nul_traversal(restricted_sandbox):
    """resolve() fails on a NUL, and the ZIP fallback then approved the whole
    path on its harmless ``<root>/ok.zip`` prefix."""
    evil = os.path.join(
        restricted_sandbox, "ok.zip", "x\x00", "..", "..", "..", "..", "etc", "passwd"
    )
    with pytest.raises(PermissionError):
        pathsec.validate_path(evil, context="probe")


@pytest.mark.skipif(not _POSIX, reason="the hardened opener is POSIX-only")
def test_hardened_write_does_not_truncate_a_hardlinked_outside_file(pathsec_sandbox):
    """O_TRUNC at open time zeroed a hardlinked outside inode before the
    st_nlink check refused it; truncation is now deferred until after."""
    root, outside = pathsec_sandbox
    victim = outside / "victim"
    victim.write_text("ORIGINAL", encoding="utf-8")
    hard = root / "model.json"
    try:
        os.link(str(victim), str(hard))
    except OSError:
        pytest.skip("cross-directory hardlinks are not permitted here")
    with pytest.raises(PermissionError):
        pathsec.open(str(hard), "w", context="probe")
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"


# --- nltk.data.make_staging_dir --------------------------------------------


@pytest.mark.parametrize("prefix", ["../evil_", "a/b", "a\\b", "x\x00", ".."])
def test_make_staging_dir_refuses_a_path_shaped_prefix(restricted_sandbox, prefix):
    from nltk.data import make_staging_dir

    with pytest.raises(ValueError):
        make_staging_dir(prefix=prefix)


def test_make_staging_dir_stages_privately_inside_the_root(restricted_sandbox):
    from nltk.data import make_staging_dir

    staged = make_staging_dir(prefix="nltk_probe_")
    real = os.path.realpath(staged)
    assert real.startswith(os.path.realpath(restricted_sandbox) + os.sep)
    assert os.path.basename(staged).startswith("nltk_probe_")
    assert pathsec.is_private_dir(staged)
