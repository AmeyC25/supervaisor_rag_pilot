import os, sys, importlib.util, importlib.machinery

# Locate the real hyphenated directory
_THIS_DIR = os.path.dirname(__file__)
_TARGET_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", "csm-streaming"))

# A meta-path finder that maps `csm_streaming.*` to files/dirs inside `csm-streaming`
class _HyphenFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        prefix = __name__ + "."
        if fullname == __name__:
            return None
        if not fullname.startswith(prefix):
            return None

        rel = fullname[len(prefix):].replace(".", os.sep)

        # package?
        pkg_init = os.path.join(_TARGET_ROOT, rel, "__init__.py")
        if os.path.isfile(pkg_init):
            return importlib.util.spec_from_file_location(
                fullname, pkg_init, submodule_search_locations=[os.path.dirname(pkg_init)]
            )

        # simple module?
        mod_py = os.path.join(_TARGET_ROOT, rel + ".py")
        if os.path.isfile(mod_py):
            return importlib.util.spec_from_file_location(fullname, mod_py)

        return None

# Install once
if not any(isinstance(f, _HyphenFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _HyphenFinder())

# Optional: re-export common symbols for convenience
# try:
#     from .stt_tts import *  # noqa
# except Exception:
#     pass
