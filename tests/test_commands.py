from rtagent.commands import Command, LineParser, parse


def test_parse_each_verb():
    assert parse("click 512 300") == Command("click", x=512, y=300)
    assert parse("click Assign, row 3 @ 512 300") == Command("click", x=512, y=300, text="Assign, row 3")
    assert parse("double 1 2") == Command("double", x=1, y=2)
    assert parse("type hello world") == Command("type", text="hello world")
    assert parse("key Enter") == Command("key", text="Enter")
    assert parse("scroll down") == Command("scroll", text="down")
    assert parse("done") == Command("done")


def test_parse_tolerates_small_model_habits():
    assert parse("click (512, 300)") == Command("click", x=512, y=300)
    assert parse("- click [512,300]") == Command("click", x=512, y=300)
    assert parse('type "VPN"') == Command("type", text="VPN")


def test_invalid_lines_are_rejected():
    for bad in ["", "click", "click 10", "click 2000 5", "rm -rf /", "scroll sideways", "key Banana", "type"]:
        assert parse(bad) is None


def test_line_parser_emits_only_complete_lines():
    p = LineParser()
    assert p.feed("click 51") == []
    assert p.feed("2 300") == []                      # could still become 3001
    assert p.feed("\ntyp") == [Command("click", x=512, y=300)]
    assert p.feed("e hi\ndone") == [Command("type", text="hi")]
    assert p.close() == [Command("done")]
