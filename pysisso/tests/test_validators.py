from pysisso.validators import is_complete_output


def test_is_complete_output(tmp_path):
    output = tmp_path / "SISSO.out"
    assert is_complete_output(output) is False

    output.write_text("Version SISSO.3.5\nHave a nice day !\n", encoding="utf-8")
    assert is_complete_output(output) is True

    output.write_text("Version SISSO.3.5\n", encoding="utf-8")
    assert is_complete_output(output) is False
