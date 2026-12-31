import pytest

from deskmate.prompts import PROMPTS_DIR, Prompt, PromptError, load_prompt, names, versions


def write(directory, name, version, text):
    folder = directory / name
    folder.mkdir(exist_ok=True)
    (folder / f"{version}.md").write_text(text, encoding="utf-8")


def test_load_reads_the_text_and_the_header(tmp_path):
    write(tmp_path, "triage", "v1", "---\nchange: first draft\n---\nSort the ticket.\n")
    prompt = load_prompt("triage", "v1", directory=tmp_path)
    assert prompt.text == "Sort the ticket."
    assert prompt.meta == {"change": "first draft"}
    assert prompt.label == "triage/v1"


def test_a_file_without_a_header_is_all_prompt(tmp_path):
    write(tmp_path, "triage", "v1", "Sort the ticket.\n---\nnot a header\n")
    assert load_prompt("triage", "v1", directory=tmp_path).text.startswith("Sort the ticket.\n---")


def test_no_version_means_the_highest_number_not_the_last_name(tmp_path):
    for version in ("v1", "v2", "v10", "vague"):
        write(tmp_path, "answer", version, f"text of {version}")
    assert versions("answer", tmp_path) == ["v1", "v2", "v10", "vague"]
    assert load_prompt("answer", directory=tmp_path).version == "v10"


def test_named_versions_only_must_be_asked_for_by_name(tmp_path):
    write(tmp_path, "lab", "broken", "x")
    write(tmp_path, "lab", "fixed", "y")
    with pytest.raises(PromptError, match="name one of: broken, fixed"):
        load_prompt("lab", directory=tmp_path)
    assert load_prompt("lab", "fixed", directory=tmp_path).text == "y"


def test_unknown_name_and_unknown_version_say_what_exists(tmp_path):
    write(tmp_path, "answer", "v1", "x")
    with pytest.raises(PromptError, match="no prompt named 'nope'"):
        load_prompt("nope", directory=tmp_path)
    with pytest.raises(PromptError, match="it has: v1"):
        load_prompt("answer", "v9", directory=tmp_path)


def test_render_fills_fields_and_leaves_single_braces_alone():
    prompt = Prompt(
        "p", "v1", 'Reply as {"label": "..."}.\n<articles>{{articles}}</articles>\n{{ input }}'
    )
    assert prompt.fields == ["articles", "input"]
    out = prompt.render(articles="A", input="hello")
    assert out == 'Reply as {"label": "..."}.\n<articles>A</articles>\nhello'


def test_render_fails_loudly_on_a_missing_field():
    prompt = Prompt("answer", "v1", "{{articles}} {{input}}")
    with pytest.raises(PromptError, match="answer/v1 needs a value for: input"):
        prompt.render(articles="A")


def test_render_fails_on_a_value_the_prompt_does_not_use():
    with pytest.raises(PromptError, match="no field named: artcles"):
        Prompt("answer", "v1", "no fields here").render(artcles="A")


def test_a_value_that_looks_like_a_field_is_not_filled_in_again():
    prompt = Prompt("p", "v1", "{{input}} | {{articles}}")
    assert prompt.render(input="{{articles}}", articles="A") == "{{articles}} | A"


def test_the_repo_prompts_all_load():
    assert {"answer", "triage", "lab-format", "lab-grounding", "lab-unusual"} <= set(names())
    for name in names():
        for version in versions(name):
            prompt = load_prompt(name, version)
            assert prompt.text and set(prompt.fields) <= {"articles", "input"}
    assert load_prompt("answer").version == "v3"
    assert PROMPTS_DIR.name == "prompts"


def test_each_answer_version_differs_from_v1_by_one_line():
    """The debugging lesson changes one thing at a time. Keep it that way."""
    v1 = load_prompt("answer", "v1").text.splitlines()
    for version in ("v2", "v3"):
        other = load_prompt("answer", version).text.splitlines()
        changed = set(v1) ^ set(other)
        assert 1 <= len(changed) <= 2, (version, changed)


def test_a_header_value_with_an_unquoted_colon_gives_a_clear_error(tmp_path, monkeypatch):
    import deskmate.prompts as prompts

    folder = tmp_path / "demo"
    folder.mkdir()
    (folder / "bad.md").write_text("---\nchange: my fix: shorter\n---\nHello\n")
    (folder / "good.md").write_text('---\nchange: "my fix: shorter"\n---\nHello\n')
    monkeypatch.setattr(prompts, "PROMPTS_DIR", tmp_path)
    assert prompts.load_prompt("demo", "good").meta["change"] == "my fix: shorter"
    with pytest.raises(prompts.PromptError, match="double quotes"):
        prompts.load_prompt("demo", "bad")
