def test_python_path_importable():
    import src  # noqa: F401
    import src.api  # noqa: F401
    import src.sim  # noqa: F401
    import src.geometry  # noqa: F401
    import src.heuristic  # noqa: F401
    import src.rl  # noqa: F401
    import src.run  # noqa: F401
