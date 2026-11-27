def test_pympdata_import():
    import PyMPDATA

    assert hasattr(PyMPDATA, "Solver")


def test_pympdata_examples_import():
    from PyMPDATA_examples import Arabas_and_Farhat_2020

    assert Arabas_and_Farhat_2020 is not None
