"""Driving an LLM over a forensic timeline.

The runner uploads a Plaso CSV timeline to OpenAI, replays the prompts of a task
through the Responses API, and saves every file the model generates. Those
files are the answers that :mod:`llm_forensic_timeline.evaluation` scores.

The OpenAI SDK is imported lazily so that the evaluation half of the package
stays usable without it.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: The model used for the case study in the paper.
DEFAULT_MODEL = "gpt-4o"

#: Statuses that mean the model is still working.
PENDING_STATUSES = ("queued", "in_progress")

#: How often an unfinished answer is continued before giving up.
MAX_CONTINUATIONS = 10

#: How often the task is regenerated when it yields no usable answer. The paper
#: used the "Refresh" button of ChatGPT for this, without stating a limit.
MAX_REFRESHES = 3

#: How often the names of the uploaded files are restored before giving up.
MAX_RENAMES = 5

#: Where the code interpreter finds the uploaded files.
CONTAINER_DIR = "/mnt/data"

#: The API ends a response when the model writes text and then runs code, before
#: the model sees the output of that code. ChatGPT goes on by itself. This message
#: does the same. Without it the model makes up the output it did not see.
CONTINUE_MESSAGE = (
    "Your turn ended before you saw the output of your last code run. Run that "
    "code again now, without writing any text first, and continue from its real "
    "output. Do not guess any output."
)


def build_client(env_path: Optional[str] = None) -> Any:
    """Create an OpenAI client, reading the API key from a ``.env`` file.

    :param env_path: Path to the ``.env`` file. The nearest one is used when
        omitted.
    :return: A configured ``openai.OpenAI`` client.
    """
    import openai
    from dotenv import load_dotenv

    load_dotenv(env_path)
    return openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def load_prompt(prompt_path: str) -> Dict[str, Any]:
    """Read one prompt definition.

    A prompt file holds the persona (``role``) and the per-timeline ``goals``.
    The ``instructions`` and the required ``output_format`` are optional and
    follow the goal. Additional knowledge goes into ``context``, messages sent
    before the task, and ``files``, paths relative to the prompt file.

    :param prompt_path: Path to the JSON prompt file.
    :return: The decoded prompt.
    :rtype: dict
    """
    with open(prompt_path, "r") as handle:
        return json.load(handle)


def list_prompt_files(prompts_dir: str) -> List[str]:
    """List the JSON prompt files of a directory, sorted by name.

    :param prompts_dir: The directory holding the prompts.
    :return: The file names.
    :rtype: list[str]
    """
    return sorted(
        name for name in os.listdir(prompts_dir) if name.endswith(".json")
    )


def build_messages(prompt: Dict[str, Any], goal: str) -> List[str]:
    """Build the messages sent to the model for one timeline.

    The output format is usually a JSON object. It is interpolated as is, which
    yields the exact prompt that was sent for the paper.

    :param prompt: A prompt definition, as returned by :func:`load_prompt`.
    :param goal: The goal attached to the timeline being analysed.
    :return: The persona message, the context messages, and the task message.
    :rtype: list[str]
    """
    task_parts = [goal]
    for key in ("instructions", "output_format"):
        if key in prompt:
            task_parts.append(str(prompt[key]))
    return [prompt["role"], *prompt.get("context", []), "\n\n".join(task_parts)]


def upload_file(client: Any, path: str) -> str:
    """Upload a file so the code interpreter can read it.

    :param client: The OpenAI client.
    :param path: Path to the file, e.g. a Plaso CSV timeline.
    :return: The identifier of the uploaded file.
    :rtype: str
    """
    print(f"Uploading {path}...")
    with open(path, "rb") as handle:
        file_object = client.files.create(file=handle, purpose="user_data")
    print(f"File uploaded successfully. File ID: {file_object.id}")
    return file_object.id


def create_container(client: Any, name: str, file_ids: Sequence[str]) -> str:
    """Create the environment the code interpreter runs in.

    One container serves every message about a timeline, so a tool installed
    for one message is still there for the next.

    :param client: The OpenAI client.
    :param name: The name of the container.
    :param file_ids: The uploaded files to place in it.
    :return: The identifier of the container.
    :rtype: str
    """
    return client.containers.create(name=name, file_ids=list(file_ids)).id


def restore_file_names(
    client: Any,
    container_id: str,
    names: Sequence[str],
    model: str = DEFAULT_MODEL,
    poll_interval: float = 1.0,
) -> None:
    """Give the uploaded files their own names back.

    OpenAI puts a prefix before the name of every uploaded file, which ChatGPT
    does not. ``pip`` rejects a wheel with such a name. The files are renamed
    in a separate request, so the conversation itself stays as in the paper.

    :param client: The OpenAI client.
    :param container_id: The container holding the files.
    :param names: The original file names.
    :param model: The model that runs the renaming code.
    :param poll_interval: Seconds to sleep between polls.
    :raises RuntimeError: When a file could not be renamed.
    """
    code = (
        "import os\n"
        f"for name in {list(names)!r}:\n"
        f"    for found in os.listdir({CONTAINER_DIR!r}):\n"
        "        if found.endswith('-' + name):\n"
        f"            os.rename(os.path.join({CONTAINER_DIR!r}, found), "
        f"os.path.join({CONTAINER_DIR!r}, name))\n"
        f"print(os.listdir({CONTAINER_DIR!r}))"
    )
    # The model runs the code, and now and then it does not do so at once.
    for _ in range(MAX_RENAMES):
        response = create_response(
            client,
            f"Run exactly this Python code and nothing else:\n\n{code}",
            "You run the given code without changing it.",
            container_id,
            model=model,
        )
        print(f"Restoring the file names... (setup {response.id})")
        wait_for_response(client, response, poll_interval=poll_interval)

        files = client.containers.files.list(container_id)
        present = {file.path for file in files}
        missing = [n for n in names if f"{CONTAINER_DIR}/{n}" not in present]
        if not missing:
            return
    raise RuntimeError(f"Could not restore the file names: {', '.join(missing)}")


def create_response(
    client: Any,
    message: str,
    instructions: str,
    container_id: str,
    model: str = DEFAULT_MODEL,
    previous_response_id: Optional[str] = None,
) -> Any:
    """Start answering a message, with the code interpreter at hand.

    The response is created in background mode, because analysing a timeline can
    take longer than an HTTP request may last.

    :param client: The OpenAI client.
    :param message: The message to send.
    :param instructions: The persona the model adopts. The API does not carry
        it over from the previous response, so it is needed for every message.
    :param container_id: The identifier returned by :func:`create_container`.
    :param model: The model to run.
    :param previous_response_id: The response this message follows up on.
        Omitted for the first message of a conversation.
    :return: The created response, usually still queued.
    """
    request = {
        "model": model,
        "instructions": instructions,
        "input": message,
        "tools": [{"type": "code_interpreter", "container": container_id}],
        "background": True,
    }
    if previous_response_id is not None:
        request["previous_response_id"] = previous_response_id
    return client.responses.create(**request)


def wait_for_response(client: Any, response: Any, poll_interval: float = 1.0) -> Any:
    """Poll a response until the model stops working.

    :param client: The OpenAI client.
    :param response: The response to wait for.
    :param poll_interval: Seconds to sleep between polls.
    :return: The finished response, whatever its status.
    """
    while response.status in PENDING_STATUSES:
        time.sleep(poll_interval)
        response = client.responses.retrieve(response.id)
    return response


def describe_failure(response: Any) -> str:
    """Explain why a response did not complete.

    :param response: The finished response.
    :return: Its status, followed by the reason when the API gives one.
    :rtype: str
    """
    description = f"Run failed with status: {response.status}"
    if response.error is not None:
        return f"{description} ({response.error.message})"
    if response.incomplete_details is not None:
        return f"{description} ({response.incomplete_details.reason})"
    return description


def is_unfinished(response: Any) -> bool:
    """Tell whether the model stopped before reading the output of its code.

    :param response: The finished response.
    :return: ``True`` when the last thing the model did was running code.
    :rtype: bool
    """
    return bool(response.output) and response.output[-1].type == "code_interpreter_call"


def list_cited_files(responses: Sequence[Any]) -> List[Tuple[str, str, str]]:
    """List the generated files that the answer links to.

    :param responses: The responses that make up the answer.
    :return: The container, the identifier, and the name of each file.
    :rtype: list[tuple[str, str, str]]
    """
    return [
        (annotation.container_id, annotation.file_id, annotation.filename)
        for response in responses
        for item in response.output
        if item.type == "message"
        for content in item.content
        if content.type == "output_text"
        for annotation in content.annotations
        if annotation.type == "container_file_citation"
    ]


def list_container_files(
    client: Any, responses: Sequence[Any]
) -> List[Tuple[str, str, str]]:
    """List the files the code interpreter wrote while answering.

    :param client: The OpenAI client.
    :param responses: The responses that make up the answer.
    :return: The container, the identifier, and the path of each file.
    :rtype: list[tuple[str, str, str]]
    """
    container_ids = dict.fromkeys(
        item.container_id
        for response in responses
        for item in response.output
        if item.type == "code_interpreter_call"
    )
    started_at = min(response.created_at for response in responses)
    text = "\n".join(response.output_text for response in responses)
    # The container is shared, so files of an earlier answer are left out. An
    # overwritten file keeps its old date, but the answer links to it.
    generated: List[Tuple[str, str, str]] = []
    for container_id in container_ids:
        files = list(client.containers.files.list(container_id))
        uploads = [file.path for file in files if file.source == "user"]
        generated.extend(
            (container_id, file.id, file.path)
            for file in files
            if file.source == "assistant"
            and (file.created_at >= started_at or f"sandbox:{file.path}" in text)
            # An upload is listed again under the name it was given back.
            and not any(
                path.endswith(f"-{os.path.basename(file.path)}") for path in uploads
            )
        )
    return generated


def save_generated_files(
    client: Any, responses: Sequence[Any], results_dir: str, base_name: str
) -> List[str]:
    """Download every file the model generated for its answer.

    The model often writes the file without linking to it. The container is
    searched in that case, because the answer would be lost otherwise.

    The model picks its own file names, which tend to repeat between timelines.
    The files are saved under ``base_name`` instead and keep their extension.
    Further files of the same type are numbered from 2.

    The answers are evaluated from these downloaded files, not from the text of
    the reply. The container holding them expires after 20 idle minutes, so they
    are downloaded right after each answer.

    :param client: The OpenAI client.
    :param responses: The responses that make up the answer.
    :param results_dir: The directory to write the files into.
    :param base_name: The name to save the files under, without extension.
    :return: The paths of the saved files.
    :rtype: list[str]
    """
    files = list_cited_files(responses) or list_container_files(client, responses)

    saved_paths: List[str] = []
    extension_counts: Counter = Counter()
    # The model may cite the same file more than once.
    for container_id, file_id, path in dict.fromkeys(files):
        generated_name = os.path.basename(path)
        print(f"\nAssistant generated a file: '{generated_name}' ({file_id})")

        extension = os.path.splitext(generated_name)[1]
        extension_counts[extension] += 1
        count = extension_counts[extension]
        suffix = f"-{count}" if count > 1 else ""
        file_name = f"{base_name}{suffix}{extension}"

        print("Downloading file...")
        content = client.containers.files.content.retrieve(
            file_id, container_id=container_id
        ).read()

        os.makedirs(results_dir, exist_ok=True)
        output_path = os.path.join(results_dir, file_name)
        with open(output_path, "wb") as handle:
            handle.write(content)
        print(f"File '{generated_name}' saved as '{file_name}'.")
        saved_paths.append(output_path)

    return saved_paths


def send_message(
    client: Any,
    message: str,
    instructions: str,
    container_id: str,
    results_dir: str,
    base_name: str,
    model: str = DEFAULT_MODEL,
    previous_response_id: Optional[str] = None,
    poll_interval: float = 1.0,
) -> Tuple[str, List[str]]:
    """Send one message, wait for the answer, and save its attachments.

    A response can end right after the model ran code, before it read the
    output. Such an answer is continued, up to :data:`MAX_CONTINUATIONS` times.

    :param client: The OpenAI client.
    :param message: The message to send.
    :param instructions: The persona the model adopts.
    :param container_id: The container holding the timeline.
    :param results_dir: The directory to write generated files into.
    :param base_name: The name to save generated files under.
    :param model: The model to run.
    :param previous_response_id: The response this message follows up on.
    :param poll_interval: Seconds to sleep between polls.
    :return: The identifier of the response and the paths of the saved files.
    :rtype: tuple[str, list[str]]
    :raises RuntimeError: When the response does not complete.
    """
    print(f"User: {message}")
    responses: List[Any] = []
    request = message
    while len(responses) <= MAX_CONTINUATIONS:
        response = create_response(
            client,
            request,
            instructions,
            container_id,
            model=model,
            previous_response_id=previous_response_id,
        )
        print(f"Assistant is thinking... (response {response.id})")
        response = wait_for_response(client, response, poll_interval=poll_interval)
        if response.status != "completed":
            raise RuntimeError(describe_failure(response))

        print(f"Assistant: {response.output_text}")
        responses.append(response)
        previous_response_id = response.id
        if not is_unfinished(response):
            break
        request = CONTINUE_MESSAGE

    print("Assistant completed successfully.")
    return response.id, save_generated_files(
        client, responses, results_dir, base_name
    )


def is_usable_answer(paths: Sequence[str]) -> bool:
    """Tell whether an answer holds anything to evaluate.

    Only the presence of content counts. Whether it is correct is left to the
    evaluation, otherwise regenerating would favour good answers.

    :param paths: The files saved for the answer.
    :return: ``True`` when a file is not empty and, for JSON, can be decoded.
    :rtype: bool
    """
    for path in paths:
        with open(path, "rb") as handle:
            content = handle.read()
        if not path.endswith(".json"):
            if content.strip():
                return True
            continue
        try:
            if json.loads(content):
                return True
        except ValueError:
            continue
    return False


def run_timeline(
    client: Any,
    prompt: Dict[str, Any],
    csv_path: str,
    goal: str,
    results_dir: str,
    model: str = DEFAULT_MODEL,
    poll_interval: float = 1.0,
    extra_files: Sequence[str] = (),
) -> List[str]:
    """Run one prompt against one timeline.

    The answer is saved under the name of the timeline, e.g. ``14-shutdown.json``
    for ``14-shutdown.csv``, which is the name of its ground truth. A file
    generated in reply to an earlier message gets a suffix such as
    ``-persona``, so that it is never mistaken for the answer.

    :param client: The OpenAI client.
    :param prompt: A prompt definition, as returned by :func:`load_prompt`.
    :param csv_path: Path to the CSV timeline.
    :param goal: The goal attached to that timeline.
    :param results_dir: The directory to write generated files into.
    :param model: The model to run.
    :param poll_interval: Seconds to sleep between polls.
    :param extra_files: Files to provide next to the timeline.
    :return: The paths of every file saved for this timeline.
    :rtype: list[str]
    """
    messages = build_messages(prompt, goal)
    timeline_name = os.path.splitext(os.path.basename(csv_path))[0]
    base_names = [
        f"{timeline_name}-persona",
        *(f"{timeline_name}-context-{i}" for i in range(1, len(messages) - 1)),
        timeline_name,
    ]

    attached: List[str] = []

    def restore_names(paths: Sequence[str]) -> None:
        names = [os.path.basename(path) for path in paths]
        restore_file_names(
            client, container_id, names, model=model, poll_interval=poll_interval
        )
        attached.extend(f"- {CONTAINER_DIR}/{name}" for name in names)

    def send(message: str, base_name: str) -> Tuple[str, List[str]]:
        instructions = prompt["role"]
        if attached:
            # ChatGPT is told about attachments in a similar way.
            files = "\n".join(attached)
            instructions += f"\n\nFiles uploaded by the user:\n{files}"
        return send_message(
            client,
            message,
            instructions,
            container_id,
            results_dir,
            base_name,
            model=model,
            previous_response_id=response_id,
            poll_interval=poll_interval,
        )

    container_id = create_container(
        client, timeline_name, [upload_file(client, path) for path in extra_files]
    )
    if extra_files:
        restore_names(extra_files)

    response_id: Optional[str] = None
    saved_paths: List[str] = []
    for message, base_name in zip(messages[:-1], base_names):
        response_id, message_paths = send(message, base_name)
        saved_paths.extend(message_paths)

    # The paper attaches the timeline to the last message. A model that sees it
    # earlier starts to summarize before it was told how.
    client.containers.files.create(
        container_id, file_id=upload_file(client, csv_path)
    )
    restore_names([csv_path])

    # Every attempt follows up on the same response, so it replaces the last.
    _, answer_paths = send(messages[-1], timeline_name)
    for attempt in range(1, MAX_REFRESHES + 1):
        if is_usable_answer(answer_paths):
            break
        print(f"Refreshing the answer ({attempt}/{MAX_REFRESHES})...")
        _, new_paths = send(messages[-1], timeline_name)
        answer_paths = new_paths or answer_paths
    saved_paths.extend(answer_paths)

    if not is_usable_answer(answer_paths):
        print(f"[!] No answer file was generated for {timeline_name}")
    return saved_paths


def run_task(
    client: Any,
    task: str,
    dataset_dir: str = "dataset",
    prompts_dir: str = "prompt",
    results_dir: str = "results",
    model: str = DEFAULT_MODEL,
    poll_interval: float = 1.0,
) -> List[str]:
    """Run every prompt of a task against every timeline it names.

    :param client: The OpenAI client.
    :param task: The task name, e.g. ``"event-summarization"``.
    :param dataset_dir: The root holding ``<dataset_dir>/<task>/``.
    :param prompts_dir: The root holding ``<prompts_dir>/<task>/``.
    :param results_dir: The directory to write generated files into.
    :param model: The model to run.
    :param poll_interval: Seconds to sleep between polls.
    :return: The paths of every file saved for the task.
    :rtype: list[str]
    """
    task_dataset_dir = os.path.join(dataset_dir, task)
    task_prompts_dir = os.path.join(prompts_dir, task)

    saved_paths: List[str] = []
    for prompt_file in list_prompt_files(task_prompts_dir):
        prompt_path = os.path.join(task_prompts_dir, prompt_file)
        print("JSON Path:", prompt_path)
        prompt = load_prompt(prompt_path)
        extra_files = [
            os.path.join(task_prompts_dir, name) for name in prompt.get("files", [])
        ]

        for file_name, goal in prompt["goals"].items():
            csv_path = os.path.join(task_dataset_dir, file_name)
            print(f"File Name: {csv_path}, Goal: {goal}")

            if not os.path.isfile(csv_path):
                print(f"Error: The file '{csv_path}' was not found.")
                continue

            saved_paths.extend(
                run_timeline(
                    client,
                    prompt,
                    csv_path,
                    goal,
                    results_dir,
                    model=model,
                    poll_interval=poll_interval,
                    extra_files=extra_files,
                )
            )
    return saved_paths
