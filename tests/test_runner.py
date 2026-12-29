"""Tests for :mod:`llm_forensic_timeline.runner`."""

import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llm_forensic_timeline.runner import (
    CONTINUE_MESSAGE,
    DEFAULT_MODEL,
    MAX_CONTINUATIONS,
    MAX_REFRESHES,
    build_messages,
    create_container,
    create_response,
    list_prompt_files,
    load_prompt,
    restore_file_names,
    run_task,
    run_timeline,
    save_generated_files,
    send_message,
    upload_file,
    wait_for_response,
)

REPOSITORY = Path(__file__).resolve().parent.parent

PROMPT = {
    "task": "event-summarization",
    "type": "no-knowledge",
    "role": "I am a forensic investigator.",
    "instructions": "Summarize the high level events.",
    "output_format": "Export the results to a JSON file.",
    "goals": {"14-shutdown.csv": "Summarize the last shutdown event."},
}


def make_annotation(file_id="cfile-out", filename="summary.json"):
    """Build the citation the Responses API returns for a generated file."""
    return SimpleNamespace(
        type="container_file_citation",
        container_id="cntr-1",
        file_id=file_id,
        filename=filename,
    )


def make_response(status="completed", annotations=(), response_id="resp-1"):
    """Build a response: one code interpreter call, then the answer."""
    text = SimpleNamespace(
        type="output_text", text="Here are the results.", annotations=list(annotations)
    )
    return SimpleNamespace(
        id=response_id,
        created_at=100,
        status=status,
        error=None,
        incomplete_details=None,
        output_text=text.text,
        output=[
            SimpleNamespace(type="code_interpreter_call", container_id="cntr-1"),
            SimpleNamespace(type="message", content=[text]),
        ],
    )


def make_unfinished_response(response_id="resp-1"):
    """Build a response that stops after running code, before reading it."""
    response = make_response(response_id=response_id)
    response.output.reverse()
    return response


def make_container_file(path, source="assistant", created_at=101):
    """Build an entry of a container listing."""
    return SimpleNamespace(
        id=f"id-of-{path}",
        container_id="cntr-1",
        path=path,
        source=source,
        created_at=created_at,
    )


def make_client(statuses=("completed",), annotations=()):
    """Build a mock OpenAI client whose polls walk through ``statuses``."""
    client = MagicMock()
    client.files.create.return_value = SimpleNamespace(id="file-in")
    client.containers.files.content.retrieve.return_value = SimpleNamespace(
        read=lambda: b'{"id": 1002}'
    )
    client.containers.create.return_value = SimpleNamespace(id="cntr-1")
    # What the container holds once the uploaded files have their names back.
    client.containers.files.list.return_value = [
        make_container_file("/mnt/data/14-shutdown.csv", source="user"),
        make_container_file("/mnt/data/tool.whl", source="user"),
    ]
    turns = itertools.count(1)
    client.responses.create.side_effect = lambda **request: make_response(
        "queued", response_id=f"resp-{next(turns)}"
    )
    # The last status repeats for as long as the test keeps asking.
    remaining = itertools.chain(statuses, itertools.repeat(statuses[-1]))
    client.responses.retrieve.side_effect = lambda response_id: make_response(
        next(remaining), annotations, response_id
    )
    return client


def list_requests(client):
    """Split the requests into the conversation and the renaming of files."""
    requests = [call.kwargs for call in client.responses.create.call_args_list]
    renames = [r for r in requests if "os.rename" in r["input"]]
    return [r for r in requests if r not in renames], renames


def test_load_prompt_reads_the_definition(tmp_path):
    path = tmp_path / "no-knowledge.json"
    path.write_text(json.dumps(PROMPT))

    assert load_prompt(str(path)) == PROMPT


def test_list_prompt_files_keeps_json_only_and_sorts(tmp_path):
    for name in ["b.json", "a.json", "notes.md"]:
        (tmp_path / name).write_text("{}")

    assert list_prompt_files(str(tmp_path)) == ["a.json", "b.json"]


def test_build_messages_sends_the_persona_then_the_task():
    messages = build_messages(PROMPT, "Summarize the last shutdown event.")

    assert messages[0] == PROMPT["role"]
    assert messages[1] == (
        "Summarize the last shutdown event.\n\n"
        "Summarize the high level events.\n\n"
        "Export the results to a JSON file."
    )


def test_build_messages_accepts_the_structured_output_format_of_the_paper():
    prompt = {**PROMPT, "output_format": {"index-here": {"id": ""}}}

    messages = build_messages(prompt, "Goal.")

    # The script behind the paper interpolated the object with an f-string.
    assert messages[1].endswith("\n\n{'index-here': {'id': ''}}")


def test_build_messages_puts_the_context_before_a_bare_task():
    prompt = {"role": "Install the tool.", "context": ["This is its script."]}

    assert build_messages(prompt, "Use the tool.") == [
        "Install the tool.",
        "This is its script.",
        "Use the tool.",
    ]


def test_build_messages_accepts_every_prompt_of_the_repository():
    prompt_paths = sorted(REPOSITORY.glob("prompt*/*/*.json"))
    assert prompt_paths

    for prompt_path in prompt_paths:
        prompt = load_prompt(str(prompt_path))
        for goal in prompt["goals"].values():
            assert goal in build_messages(prompt, goal)[-1]


def test_upload_file_returns_the_file_id(tmp_path):
    csv_path = tmp_path / "14-shutdown.csv"
    csv_path.write_text("datetime,message\n")
    client = make_client()

    assert upload_file(client, str(csv_path)) == "file-in"
    assert client.files.create.call_args.kwargs["purpose"] == "user_data"


def test_create_response_runs_the_code_interpreter_in_the_container():
    client = make_client()

    create_response(client, "hello", PROMPT["role"], "cntr-1")

    kwargs = client.responses.create.call_args.kwargs
    assert kwargs["model"] == DEFAULT_MODEL
    assert kwargs["instructions"] == PROMPT["role"]
    assert kwargs["input"] == "hello"
    assert kwargs["background"] is True
    assert kwargs["tools"] == [
        {"type": "code_interpreter", "container": "cntr-1"}
    ]
    assert "previous_response_id" not in kwargs


def test_create_container_holds_every_file():
    client = make_client()

    assert create_container(client, "14-shutdown", ["file-1", "file-2"]) == "cntr-1"
    client.containers.create.assert_called_once_with(
        name="14-shutdown", file_ids=["file-1", "file-2"]
    )


def test_wait_for_response_polls_until_it_leaves_the_pending_states():
    client = make_client(statuses=("queued", "in_progress", "completed"))

    response = wait_for_response(client, make_response("queued"), poll_interval=0)

    assert response.status == "completed"
    assert client.responses.retrieve.call_count == 3


def test_save_generated_files_downloads_from_the_container(tmp_path):
    client = make_client()
    response = make_response(annotations=[make_annotation()])

    saved = save_generated_files(
        client, [response], str(tmp_path / "results"), "14-shutdown"
    )

    assert saved == [str(tmp_path / "results" / "14-shutdown.json")]
    assert (tmp_path / "results" / "14-shutdown.json").read_bytes() == b'{"id": 1002}'
    client.containers.files.content.retrieve.assert_called_once_with(
        "cfile-out", container_id="cntr-1"
    )


def test_save_generated_files_numbers_further_files_of_the_same_type(tmp_path):
    client = make_client()
    response = make_response(
        annotations=[
            make_annotation("cfile-1", "summary.json"),
            make_annotation("cfile-2", "details.json"),
            make_annotation("cfile-3", "summary.csv"),
        ]
    )

    saved = save_generated_files(client, [response], str(tmp_path), "14-shutdown")

    assert [Path(path).name for path in saved] == [
        "14-shutdown.json",
        "14-shutdown-2.json",
        "14-shutdown.csv",
    ]


def test_save_generated_files_saves_a_file_cited_twice_once(tmp_path):
    client = make_client()
    response = make_response(annotations=[make_annotation(), make_annotation()])

    saved = save_generated_files(client, [response], str(tmp_path), "14-shutdown")

    assert saved == [str(tmp_path / "14-shutdown.json")]


def test_save_generated_files_finds_a_file_the_answer_does_not_cite(tmp_path):
    client = make_client()
    client.containers.files.list.return_value = [
        make_container_file("/mnt/data/14-shutdown.csv", source="user"),
        make_container_file("/mnt/data/earlier.json", created_at=99),
        make_container_file("/mnt/data/summary.json"),
    ]

    saved = save_generated_files(
        client, [make_response()], str(tmp_path), "14-shutdown"
    )

    assert saved == [str(tmp_path / "14-shutdown.json")]
    client.containers.files.content.retrieve.assert_called_once_with(
        "id-of-/mnt/data/summary.json", container_id="cntr-1"
    )


def test_save_generated_files_finds_an_overwritten_file_the_answer_names(tmp_path):
    client = make_client()
    client.containers.files.list.return_value = [
        make_container_file("/mnt/data/earlier.json", created_at=99),
        make_container_file("/mnt/data/summary.json", created_at=99),
    ]
    response = make_response()
    response.output_text = "Download [it](sandbox:/mnt/data/summary.json)."

    save_generated_files(client, [response], str(tmp_path), "14-shutdown")

    client.containers.files.content.retrieve.assert_called_once_with(
        "id-of-/mnt/data/summary.json", container_id="cntr-1"
    )


def test_save_generated_files_prefers_the_cited_files(tmp_path):
    client = make_client()
    client.containers.files.list.return_value = [
        make_container_file("/mnt/data/draft.json")
    ]
    response = make_response(annotations=[make_annotation()])

    save_generated_files(client, [response], str(tmp_path), "14-shutdown")

    client.containers.files.content.retrieve.assert_called_once_with(
        "cfile-out", container_id="cntr-1"
    )


def test_run_timeline_regenerates_the_task_until_it_yields_an_answer(tmp_path):
    csv_path = tmp_path / "14-shutdown.csv"
    csv_path.write_text("datetime,message\n")
    client = make_client(annotations=[make_annotation()])
    contents = iter([b"persona file", b"{}", b"not json", b'{"0": {}}'])
    client.containers.files.content.retrieve.side_effect = lambda *_, **__: (
        SimpleNamespace(read=lambda: next(contents))
    )

    run_timeline(
        client, PROMPT, str(csv_path), "Goal.", str(tmp_path), poll_interval=0
    )

    (persona, *tasks), _ = list_requests(client)
    assert persona["input"] == PROMPT["role"]
    assert [task["input"] for task in tasks] == [build_messages(PROMPT, "Goal.")[1]] * 3
    # Like the Refresh button, each attempt replaces the previous one.
    assert {task["previous_response_id"] for task in tasks} == {"resp-1"}
    assert (tmp_path / "14-shutdown.json").read_bytes() == b'{"0": {}}'


def test_restore_file_names_runs_outside_the_conversation():
    client = make_client()

    restore_file_names(client, "cntr-1", ["14-shutdown.csv", "tool.whl"], "gpt-4o")

    request = client.responses.create.call_args.kwargs
    assert "14-shutdown.csv" in request["input"]
    assert "previous_response_id" not in request


def test_restore_file_names_tries_again_when_a_file_kept_its_prefix():
    client = make_client()
    prefixed = [make_container_file("/mnt/data/file-1-tool.whl", source="user")]
    client.containers.files.list.side_effect = [
        prefixed,
        [*prefixed, make_container_file("/mnt/data/tool.whl")],
    ]

    restore_file_names(client, "cntr-1", ["tool.whl"], "gpt-4o", poll_interval=0)

    assert client.responses.create.call_count == 2


def test_restore_file_names_fails_when_a_file_keeps_its_prefix():
    client = make_client()

    with pytest.raises(RuntimeError, match="other.csv"):
        restore_file_names(
            client, "cntr-1", ["other.csv"], "gpt-4o", poll_interval=0
        )


def test_run_timeline_attaches_the_timeline_to_the_task_only(tmp_path):
    csv_path = tmp_path / "14-shutdown.csv"
    csv_path.write_text("datetime,message\n")
    tool_path = tmp_path / "tool.whl"
    tool_path.write_text("wheel")
    client = make_client(annotations=[make_annotation()])
    client.files.create.side_effect = lambda file, purpose: SimpleNamespace(
        id=f"id-of-{Path(file.name).name}"
    )
    requests_before_the_timeline = []
    client.containers.files.create.side_effect = lambda *_, **__: (
        requests_before_the_timeline.extend(list_requests(client)[0])
    )

    run_timeline(
        client,
        PROMPT,
        str(csv_path),
        "Goal.",
        str(tmp_path),
        poll_interval=0,
        extra_files=[str(tool_path)],
    )

    client.containers.create.assert_called_once_with(
        name="14-shutdown", file_ids=["id-of-tool.whl"]
    )
    client.containers.files.create.assert_called_once_with(
        "cntr-1", file_id="id-of-14-shutdown.csv"
    )
    assert [r["input"] for r in requests_before_the_timeline] == [PROMPT["role"]]
    (persona, task), renames = list_requests(client)
    assert "/mnt/data/tool.whl" in persona["instructions"]
    assert "14-shutdown.csv" not in persona["instructions"]
    assert "/mnt/data/tool.whl" in task["instructions"]
    assert "/mnt/data/14-shutdown.csv" in task["instructions"]
    assert len(renames) == 2


def test_run_timeline_mentions_no_files_before_there_are_any(tmp_path):
    csv_path = tmp_path / "14-shutdown.csv"
    csv_path.write_text("datetime,message\n")
    client = make_client(annotations=[make_annotation()])

    run_timeline(
        client, PROMPT, str(csv_path), "Goal.", str(tmp_path), poll_interval=0
    )

    (persona, _), _ = list_requests(client)
    assert "uploaded" not in persona["instructions"]


def test_save_generated_files_ignores_a_renamed_upload(tmp_path):
    client = make_client()
    # Renaming makes the container list the upload a second time.
    client.containers.files.list.return_value = [
        make_container_file("/mnt/data/file-1-14-shutdown.csv", source="user"),
        make_container_file("/mnt/data/14-shutdown.csv"),
        make_container_file("/mnt/data/summary.json"),
    ]

    saved = save_generated_files(
        client, [make_response()], str(tmp_path), "14-shutdown"
    )

    assert [Path(path).name for path in saved] == ["14-shutdown.json"]


def test_run_timeline_warns_when_the_task_yields_no_file(tmp_path, capsys):
    csv_path = tmp_path / "14-shutdown.csv"
    csv_path.write_text("datetime,message\n")
    client = make_client(statuses=("completed", "completed"))

    run_timeline(
        client, PROMPT, str(csv_path), "Goal.", str(tmp_path), poll_interval=0
    )

    assert "[!] No answer file was generated for 14-shutdown" in capsys.readouterr().out
    # The persona, the renaming, and the task with every refresh.
    assert client.responses.create.call_count == 2 + 1 + MAX_REFRESHES


def test_save_generated_files_ignores_other_citations(tmp_path):
    client = make_client()
    response = make_response(annotations=[SimpleNamespace(type="url_citation")])

    assert save_generated_files(client, [response], str(tmp_path), "14-shutdown") == []


@pytest.mark.parametrize("status", ["failed", "incomplete", "cancelled"])
def test_send_message_raises_when_the_response_does_not_complete(tmp_path, status):
    client = make_client(statuses=(status,))

    with pytest.raises(RuntimeError, match=f"Run failed with status: {status}"):
        send_message(
            client,
            "hello",
            PROMPT["role"],
            "cntr-1",
            str(tmp_path),
            "14-shutdown",
            poll_interval=0,
        )


def test_send_message_reports_why_the_response_failed(tmp_path):
    client = make_client()
    failed = make_response("failed")
    failed.error = SimpleNamespace(message="The model is overloaded.")
    client.responses.retrieve.side_effect = [failed]

    with pytest.raises(RuntimeError, match="The model is overloaded."):
        send_message(
            client,
            "hello",
            PROMPT["role"],
            "cntr-1",
            str(tmp_path),
            "14-shutdown",
            poll_interval=0,
        )


def test_send_message_continues_an_answer_that_stops_after_running_code(tmp_path):
    client = make_client()
    client.responses.retrieve.side_effect = [
        make_unfinished_response("resp-1"),
        make_response(annotations=[make_annotation()], response_id="resp-2"),
    ]

    response_id, saved = send_message(
        client,
        "hello",
        PROMPT["role"],
        "cntr-1",
        str(tmp_path),
        "14-shutdown",
        poll_interval=0,
    )

    follow_up = client.responses.create.call_args_list[1].kwargs
    assert follow_up["input"] == CONTINUE_MESSAGE
    assert follow_up["previous_response_id"] == "resp-1"
    assert response_id == "resp-2"
    assert saved == [str(tmp_path / "14-shutdown.json")]


def test_send_message_stops_continuing_at_the_limit(tmp_path):
    client = make_client()
    client.responses.create.side_effect = lambda **request: make_response("queued")
    client.responses.retrieve.side_effect = lambda _: make_unfinished_response()

    send_message(
        client,
        "hello",
        PROMPT["role"],
        "cntr-1",
        str(tmp_path),
        "14-shutdown",
        poll_interval=0,
    )

    assert client.responses.create.call_count == 1 + MAX_CONTINUATIONS


def test_run_timeline_sends_both_messages_in_one_conversation(tmp_path):
    csv_path = tmp_path / "14-shutdown.csv"
    csv_path.write_text("datetime,message\n")
    client = make_client(annotations=[make_annotation()])

    run_timeline(
        client,
        PROMPT,
        str(csv_path),
        "Summarize the last shutdown event.",
        str(tmp_path / "results"),
        poll_interval=0,
    )

    (first, second), _ = list_requests(client)
    assert [first["input"], second["input"]] == build_messages(
        PROMPT, "Summarize the last shutdown event."
    )
    assert "previous_response_id" not in first
    assert second["previous_response_id"] == "resp-1"


def test_run_task_shares_one_container_with_the_files_of_the_prompt(tmp_path):
    prompt = {
        "role": "Install the tool.",
        "files": ["tool.whl"],
        "context": ["This is its script."],
        "goals": {"14-shutdown.csv": "Use the tool."},
    }
    prompts_dir = tmp_path / "prompt" / "event-summarization"
    prompts_dir.mkdir(parents=True)
    (prompts_dir / "with-knowledge.json").write_text(json.dumps(prompt))
    (prompts_dir / "tool.whl").write_text("wheel")
    dataset_dir = tmp_path / "dataset" / "event-summarization"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "14-shutdown.csv").write_text("datetime,message\n")
    client = make_client(
        statuses=("completed",) * 3, annotations=[make_annotation()]
    )
    uploaded = []
    client.files.create.side_effect = lambda file, purpose: (
        uploaded.append(Path(file.name).name)
        or SimpleNamespace(id=f"id-of-{uploaded[-1]}")
    )

    saved = run_task(
        client,
        "event-summarization",
        dataset_dir=str(tmp_path / "dataset"),
        prompts_dir=str(tmp_path / "prompt"),
        results_dir=str(tmp_path / "results"),
        poll_interval=0,
    )

    client.containers.create.assert_called_once_with(
        name="14-shutdown", file_ids=["id-of-tool.whl"]
    )
    calls, _ = list_requests(client)
    assert [call["input"] for call in calls] == build_messages(prompt, "Use the tool.")
    assert {call["tools"][0]["container"] for call in calls} == {"cntr-1"}
    assert [Path(path).name for path in saved] == [
        "14-shutdown-persona.json",
        "14-shutdown-context-1.json",
        "14-shutdown.json",
    ]


def test_run_task_skips_a_timeline_that_is_not_on_disk(tmp_path, capsys):
    prompts_dir = tmp_path / "prompt" / "event-summarization"
    prompts_dir.mkdir(parents=True)
    (prompts_dir / "no-knowledge.json").write_text(json.dumps(PROMPT))
    (tmp_path / "dataset" / "event-summarization").mkdir(parents=True)
    client = make_client()

    saved = run_task(
        client,
        "event-summarization",
        dataset_dir=str(tmp_path / "dataset"),
        prompts_dir=str(tmp_path / "prompt"),
        results_dir=str(tmp_path / "results"),
    )

    assert saved == []
    assert "was not found" in capsys.readouterr().out
    client.responses.create.assert_not_called()


def test_run_task_returns_the_saved_answers(tmp_path):
    prompts_dir = tmp_path / "prompt" / "event-summarization"
    prompts_dir.mkdir(parents=True)
    (prompts_dir / "no-knowledge.json").write_text(json.dumps(PROMPT))
    dataset_dir = tmp_path / "dataset" / "event-summarization"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "14-shutdown.csv").write_text("datetime,message\n")
    client = make_client(
        statuses=("completed", "completed"), annotations=[make_annotation()]
    )

    saved = run_task(
        client,
        "event-summarization",
        dataset_dir=str(tmp_path / "dataset"),
        prompts_dir=str(tmp_path / "prompt"),
        results_dir=str(tmp_path / "results"),
        poll_interval=0,
    )

    # Only the answer to the task carries the name the evaluation looks for.
    assert saved == [
        str(tmp_path / "results" / "14-shutdown-persona.json"),
        str(tmp_path / "results" / "14-shutdown.json"),
    ]


def test_run_task_keeps_the_answers_of_different_timelines_apart(tmp_path):
    prompt = {**PROMPT, "goals": {"0-launch-edge.csv": "A.", "14-shutdown.csv": "B."}}
    prompts_dir = tmp_path / "prompt" / "event-summarization"
    prompts_dir.mkdir(parents=True)
    (prompts_dir / "no-knowledge.json").write_text(json.dumps(prompt))
    dataset_dir = tmp_path / "dataset" / "event-summarization"
    dataset_dir.mkdir(parents=True)
    for name in prompt["goals"]:
        (dataset_dir / name).write_text("datetime,message\n")
    client = make_client()
    client.containers.files.list.return_value = [
        make_container_file(f"/mnt/data/{name}", source="user")
        for name in prompt["goals"]
    ]
    client.responses.create.side_effect = lambda **request: make_response("queued")
    client.responses.retrieve.side_effect = lambda _: make_response(
        annotations=[make_annotation()]
    )

    run_task(
        client,
        "event-summarization",
        dataset_dir=str(tmp_path / "dataset"),
        prompts_dir=str(tmp_path / "prompt"),
        results_dir=str(tmp_path / "results"),
        poll_interval=0,
    )

    saved_names = {path.name for path in (tmp_path / "results").iterdir()}
    assert {"0-launch-edge.json", "14-shutdown.json"} <= saved_names
