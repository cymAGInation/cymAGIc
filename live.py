"""Change the program while it runs.

Two ways in, both watching files once a second and both keeping everything
the running parts have learned (their attributes are left as they are; only
their code changes):

Live        for a watch-only part (modes.py, kinds.py). The finder talks to
            it through the wrapper, which guards every call: a part whose
            code fails is put back to the version before it, or, with
            nothing to go back to, stopped (its calls return nothing) until
            its file is saved again. A watch-only part can never take the
            finder down, even in its first version.

LiveGraph   for the learner (nudge_controller.py, second_tone.py). No
            wrapper: the finder, the display and the buttons keep the very
            same objects. On a save, every learner object reachable from the
            controller (the controller and what it holds: the dish map, the
            codex, the memory, the dials, ...) is moved onto the new code in
            place. Until the first save nothing is different from before.
            After it, the learner's methods are guarded: if the new code
            raises, the whole learner is put back to the version that ran
            before it and that call is run again on it; the run never sees
            the error. With nothing to go back to an error is raised as it
            always was.

For both: a file that doesn't load (a syntax error, a bad import) is
reported in the log and the running version carries on; a new version that
can't take over (a class it removed, say) is undone and reported. Going
back restores the module's own names too, so the old code doesn't call the
failed version's helpers.

Writing a new version that will be loaded into a running finder:
  * New state: give it a default on the class (`_seen = None` beside the
    methods); objects made before the change read the class's value until
    they set their own. For anything more, define after_reload(self): it is
    called on every moved object right after the change.
  * Keep state as plain data (numbers, arrays, lists, dicts) or objects of
    classes from the same file, which are moved too.
  * Each save is a change: several edits in a row are several changes,
    each one guarded.

Not reloaded: the finder's own file, and anything whose class lives in it.
"""
import collections
import importlib.util
import os
import sys
import threading
import time
import traceback
import types


def _stat(path):
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _load(mod):
    """Run the module's own file into it again. Returns the module's names
    as they were, for going back; on failure puts them back and raises.

    (Not importlib.reload, which looks the name up on sys.path again and
    can load a different file of the same name.)"""
    path = mod.__file__
    # Python checks its compiled copy against the file's time to the second
    # and its size: two saves in one second with the same size would load
    # the stale copy. Drop it so the file itself is read.
    try:
        os.remove(importlib.util.cache_from_source(path))
    except (OSError, NotImplementedError, ValueError):
        pass
    saved = dict(mod.__dict__)
    # Start from an empty module (its own __name__, __file__ and the like
    # kept), so a name the new version no longer has is gone, not left over
    # from the old one for the new code to call by mistake.
    for k in [k for k in mod.__dict__ if not (k.startswith("__") and k.endswith("__"))]:
        del mod.__dict__[k]
    try:
        spec = importlib.util.spec_from_file_location(mod.__name__, path)
        spec.loader.exec_module(mod)
    except BaseException:
        _restore(mod, saved)
        raise
    return saved


def _restore(mod, saved):
    mod.__dict__.clear()
    mod.__dict__.update(saved)


class Live:
    CHECK_S = 1.0           # how often the file is looked at
    NOTE_S = 10.0           # how long a reload note stays at the front of status()

    def __init__(self, make, log=print):
        obj = make()
        cls = type(obj)
        s = self.__dict__
        s["_live_make"] = make
        s["_live_obj"] = obj
        s["_live_log"] = log
        s["_live_module"] = sys.modules[cls.__module__]
        s["_live_name"] = cls.__name__
        s["_live_file"] = self._live_module.__file__
        s["_live_stamp"] = _stat(self._live_file)
        s["_live_checked"] = time.monotonic()
        s["_live_previous"] = None   # (class, module names) to go back to if the new one fails
        s["_live_broken"] = None     # the error, while the part is stopped
        s["_live_note"] = None       # (time, text) of the last reload
        s["reloads"] = 0

    # ── the file ──
    def check(self, force=False):
        """Load the part's file again if it has been saved since. Called on
        every update(); cheap (one stat a second)."""
        now = time.monotonic()
        if not force and now - self._live_checked < self.CHECK_S:
            return False
        self.__dict__["_live_checked"] = now
        stamp = _stat(self._live_file)
        if stamp is None or (stamp == self._live_stamp and not force):
            return False
        self.__dict__["_live_stamp"] = stamp
        return self._live_reload()

    def _live_say(self, text):
        self.__dict__["_live_note"] = (time.monotonic(), text)
        try:
            self._live_log(f"  [LIVE] {text}")
        except Exception:
            pass

    def _live_reload(self):
        name = os.path.basename(self._live_file)
        obj = self._live_obj
        old_cls = type(obj)
        mod = self._live_module
        try:
            saved = _load(mod)
            new_cls = getattr(mod, self._live_name)
        except Exception:
            self._live_say(f"{name}: the new version didn't load; the running one carries on.\n"
                           + traceback.format_exc())
            return False
        try:
            fresh = self._live_make()
        except Exception:
            fresh = None
        try:
            obj.__class__ = new_cls
            if fresh is not None and type(fresh) is new_cls:
                for k, v in fresh.__dict__.items():
                    obj.__dict__.setdefault(k, v)
            hook = getattr(obj, "after_reload", None)
            if callable(hook):
                hook()
        except Exception:
            try:
                obj.__class__ = old_cls
            except Exception:
                pass
            _restore(mod, saved)
            self._live_say(f"{name}: the new version couldn't take over the running one; "
                           "the running one carries on.\n" + traceback.format_exc())
            return False
        d = self.__dict__
        d["_live_previous"] = (old_cls, saved) if self._live_broken is None else None
        d["_live_broken"] = None
        d["reloads"] += 1
        self._live_say(f"{name}: new version running (reload {self.reloads}), "
                       "everything it had learned kept")
        return True

    # ── the part ──
    def _live_call(self, name, *a, **k):
        if name == "update":
            self.check()
        if self._live_broken is not None:
            return self._live_fallback(name)
        try:
            return getattr(self._live_obj, name)(*a, **k)
        except Exception:
            err = traceback.format_exc()
            fname = os.path.basename(self._live_file)
            prev = self._live_previous
            if prev is not None and type(self._live_obj) is not prev[0]:
                try:
                    self._live_obj.__class__ = prev[0]
                    _restore(self._live_module, prev[1])
                    self.__dict__["_live_previous"] = None
                    self._live_say(f"{fname}: the new version failed on the water and was put "
                                   "back to the one that ran before it.\n" + err)
                    return self._live_fallback(name)
                except Exception:
                    pass
            self.__dict__["_live_broken"] = err
            self._live_say(f"{fname}: stopped on an error (the finder is not affected); "
                           "save the file again and it reloads.\n" + err)
            return self._live_fallback(name)

    def _live_fallback(self, name):
        if name == "status":
            return f"{self._live_name}: stopped on an error (see the log); save {os.path.basename(self._live_file)} to retry"
        return None

    def status(self, *a, **k):
        s = self._live_call("status", *a, **k)
        note = self._live_note
        if note is not None and time.monotonic() - note[0] < self.NOTE_S and self._live_broken is None \
                and isinstance(s, str):
            return f"[new version] {s}"
        return s

    @property
    def broken(self):
        return self._live_broken

    @property
    def part(self):
        return self._live_obj

    def __getattr__(self, name):
        v = getattr(self._live_obj, name)
        if callable(v) and not isinstance(v, type):
            return lambda *a, **k: self._live_call(name, *a, **k)
        return v

    def __setattr__(self, name, value):
        setattr(self._live_obj, name, value)


_SKIP = (str, bytes, bytearray, int, float, complex, bool, type(None), type,
         types.ModuleType, types.FunctionType, types.BuiltinFunctionType,
         types.MethodType, types.CodeType, range, slice)


class LiveGraph:
    """The learner, changeable while it runs (see the module's notes)."""
    CHECK_S = 1.0
    MAX_OBJECTS = 200000     # a bound on the walk, never reached by the learner

    def __init__(self, roots, modules, log=print):
        self.roots = list(roots)
        self.modules = [m if isinstance(m, types.ModuleType) else sys.modules[m] for m in modules]
        self.log = log
        self.stamps = {m.__name__: _stat(m.__file__) for m in self.modules}
        self.checked = time.monotonic()
        self.reloads = 0
        self.note = None             # (time, text) of the last change
        self._last = None            # what the last change replaced, for going back
        self._guards = {}            # class -> its guarded subclass
        self._local = threading.local()
        self._busy = False

    # ── finding the learner's objects ──
    @staticmethod
    def _origin(cls):
        return cls.__dict__.get("__live_origin__", cls)

    def objects(self, modnames):
        """Every object reachable from the roots whose class was written in
        one of these modules."""
        out, seen, stack = [], set(), list(self.roots)
        while stack and len(seen) < self.MAX_OBJECTS:
            o = stack.pop()
            if id(o) in seen or isinstance(o, _SKIP):
                continue
            seen.add(id(o))
            t = type(o)
            if t.__module__.startswith("numpy"):
                continue
            if isinstance(o, dict):
                stack.extend(o.values())
                continue
            if isinstance(o, (list, tuple, set, frozenset, collections.deque)):
                stack.extend(o)
                continue
            if self._origin(t).__module__ in modnames:
                out.append(o)
            d = getattr(o, "__dict__", None)
            if isinstance(d, dict):
                stack.extend(d.values())
        return out

    # ── the files ──
    def check(self, force=False):
        """Load any learner file saved since the last look. Called once a
        frame; cheap (a stat per file a second)."""
        now = time.monotonic()
        if not force and now - self.checked < self.CHECK_S:
            return False
        self.checked = now
        changed = False
        for mod in self.modules:
            stamp = _stat(mod.__file__)
            if stamp is None or (stamp == self.stamps.get(mod.__name__) and not force):
                continue
            self.stamps[mod.__name__] = stamp
            changed = self._reload(mod) or changed
        return changed

    def _say(self, text):
        self.note = (time.monotonic(), text)
        try:
            self.log(f"  [LIVE] {text}")
        except Exception:
            pass

    def _reload(self, mod):
        name = os.path.basename(mod.__file__)
        objs = self.objects({mod.__name__})
        try:
            saved = _load(mod)
        except Exception:
            self._say(f"{name}: the new version didn't load; the running one carries on.\n"
                      + traceback.format_exc())
            return False
        new_classes = {v for v in mod.__dict__.values()
                       if isinstance(v, type) and v.__module__ == mod.__name__}
        moved = []
        self._busy = True
        try:
            for o in objs:
                origin = self._origin(type(o))
                new = mod.__dict__.get(origin.__name__)
                if not isinstance(new, type):
                    raise LookupError(f"class {origin.__name__} is not in the new version, "
                                      f"and a running {origin.__name__} needs it")
                prev = type(o)
                o.__class__ = self._guard(new)
                moved.append((o, prev))
            for o in objs:
                hook = getattr(o, "after_reload", None)
                if callable(hook):
                    hook()
        except Exception:
            for o, prev in reversed(moved):
                try:
                    o.__class__ = prev
                except Exception:
                    pass
            _restore(mod, saved)
            self._say(f"{name}: the new version couldn't take over the running learner; "
                      "the running one carries on.\n" + traceback.format_exc())
            return False
        finally:
            self._busy = False
        self._last = dict(mod=mod, saved=saved, new=new_classes, name=name)
        self.reloads += 1
        counts = collections.Counter(self._origin(type(o)).__name__ for o in objs)
        self._say(f"{name}: new version running (change {self.reloads}); moved onto it, "
                  "everything learned kept: " + ", ".join(f"{n} {c}" for c, n in counts.most_common()))
        return True

    # ── guarding the new code ──
    def _guard(self, cls):
        g = self._guards.get(cls)
        if g is not None:
            return g
        ns = {"__live_origin__": cls, "__module__": cls.__module__,
              "__qualname__": cls.__qualname__, "__doc__": cls.__doc__}
        for klass in cls.__mro__:
            if klass is object:
                continue
            for name, fn in vars(klass).items():
                if name in ns or not isinstance(fn, types.FunctionType):
                    continue
                if name.startswith("__") and name.endswith("__") and name != "__call__":
                    continue
                ns[name] = self._wrap(name, fn)
        g = type(cls.__name__, (cls,), ns)
        self._guards[cls] = g
        return g

    def _wrap(self, name, fn):
        graph = self

        def guarded(obj, *a, **k):
            depth = getattr(graph._local, "depth", 0)
            graph._local.depth = depth + 1
            try:
                return fn(obj, *a, **k)
            except Exception:
                # Only the outermost call decides: an error inside the new
                # code goes back out to where the finder called in.
                if depth > 0 or graph._busy or not graph._back(name, obj):
                    raise
            finally:
                graph._local.depth = depth
            return getattr(obj, name)(*a, **k)       # once more, on the version before

        guarded.__name__ = fn.__name__
        guarded.__qualname__ = fn.__qualname__
        guarded.__doc__ = fn.__doc__
        guarded.__wrapped__ = fn
        return guarded

    def _back(self, method, obj):
        """Put the learner back to the version before the last change."""
        last = self._last
        if last is None:
            return False
        self._last = None
        err = traceback.format_exc()
        _restore(last["mod"], last["saved"])
        back = 0
        for o in self.objects({last["mod"].__name__}) + [obj]:
            origin = self._origin(type(o))
            if origin in last["new"]:
                old = last["saved"].get(origin.__name__)
                if isinstance(old, type):
                    o.__class__ = old
                    back += 1
        self._say(f"{last['name']}: the new version failed in {type(obj).__name__}.{method}() and "
                  f"was put back to the version that ran before it ({back} objects); that call "
                  "was run again on it.\n" + err)
        return True


class Threaded:
    """A watch-only Live part run on its own thread, so a slow reading never
    holds up the finder's loop. The finder hands over each picture and
    carries on; the thread reads the newest one (older ones waiting are
    dropped). Reloads happen on that thread too, inside the part's update.
    Reading the part's results (latest, status) is done from the finder's
    thread: keep them plain data the part replaces whole."""

    def __init__(self, part, name="cymatic-live-part"):
        self.part = part
        self._frames = collections.deque(maxlen=1)
        self._wake = threading.Event()
        threading.Thread(target=self._run, daemon=True, name=name).start()

    def update(self, *a, **k):
        a = tuple(x.copy() if hasattr(x, "copy") and hasattr(x, "shape") else x for x in a)
        self._frames.append((a, k))
        self._wake.set()

    def _run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            while self._frames:
                a, k = self._frames.popleft()
                try:
                    self.part.update(*a, **k)       # Live guards it and reports errors
                except Exception:
                    traceback.print_exc()

    def __getattr__(self, name):
        return getattr(self.part, name)
