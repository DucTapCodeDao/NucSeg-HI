"""Registry (runs now)."""

import pytest

from nucseg.utils.registry import Registry


def test_register_and_build():
    reg = Registry("thing")

    @reg.register("Foo")
    def foo(x=1):
        return x * 2

    assert "foo" in reg and reg.build("FOO", x=3) == 6
    with pytest.raises(KeyError):
        reg.get("bar")
    with pytest.raises(KeyError):
        reg.register("foo")(foo)
