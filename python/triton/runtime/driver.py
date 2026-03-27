import os

from ..backends import backends
from ..backends import DriverBase


def _get_forced_backend_name():
    forced = os.environ.get("TRITON_ACTIVE_BACKEND", "").strip()
    if forced:
        return forced
    if os.environ.get("TRITON_CPU_BACKEND_ARCH"):
        return "ascend"
    return ""


def _create_driver():
    forced_backend = _get_forced_backend_name()
    if forced_backend:
        if forced_backend not in backends:
            raise RuntimeError(f"Requested backend override '{forced_backend}' is not registered: {sorted(backends)}")
        forced_driver = backends[forced_backend].driver
        if not forced_driver.is_active():
            raise RuntimeError(f"Requested backend override '{forced_backend}' is not active")
        return forced_driver()
    actives = [x.driver for x in backends.values() if x.driver.is_active()]
    if len(actives) != 1:
        raise RuntimeError(f"{len(actives)} active drivers ({actives}). There should only be one.")
    return actives[0]()


class LazyProxy:

    def __init__(self, init_fn):
        self._init_fn = init_fn
        self._obj = None

    def _initialize_obj(self):
        if self._obj is None:
            self._obj = self._init_fn()

    def __getattr__(self, name):
        self._initialize_obj()
        return getattr(self._obj, name)

    def __setattr__(self, name, value):
        if name in ["_init_fn", "_obj"]:
            super().__setattr__(name, value)
        else:
            self._initialize_obj()
            setattr(self._obj, name, value)

    def __delattr__(self, name):
        self._initialize_obj()
        delattr(self._obj, name)

    def __repr__(self):
        if self._obj is None:
            return f"<{self.__class__.__name__} for {self._init_fn} not yet initialized>"
        return repr(self._obj)

    def __str__(self):
        self._initialize_obj()
        return str(self._obj)


class DriverConfig:

    def __init__(self):
        self.default = LazyProxy(_create_driver)
        self.active = self.default

    def set_active(self, driver: DriverBase):
        self.active = driver

    def reset_active(self):
        self.active = self.default


driver = DriverConfig()
