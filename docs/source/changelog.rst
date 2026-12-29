Changelog
=========

0.0.3
-----

Features & Changes
^^^^^^^^^^^^^^^^^^

* Moved ``run`` from the Assistants API, which OpenAI shut down on August 26,
  2026, to the Responses API. ``create_assistant`` and ``wait_for_run`` became
  ``create_response`` and ``wait_for_response``.
* ``run`` now names each answer after its timeline, so the answers of different
  timelines no longer overwrite each other and match their ground truth.
* ``run`` also saves an answer file that the model generated without linking to
  it, and warns when a timeline yields no answer file.
* ``run`` keeps one container per timeline and continues an answer that the API
  cut off after a code run, because the model has not seen the output yet.
* A prompt can provide additional knowledge through ``files`` and ``context``,
  and ``instructions`` and ``output_format`` became optional.
  ``prompt-with-knowledge/`` holds the prompt of Fig. 2 of the paper.
* ``run`` follows the conversation of the paper more closely. ``files`` are
  attached to the persona and the timeline to the task, every file keeps its own
  name in the container, and a task that yields no usable answer is regenerated
  up to three times, like the "Refresh" button of ChatGPT.
* The ``llm`` extra now requires ``openai`` 1.83.0 or newer.

Bug Fixes
^^^^^^^^^

* Fixed ``run`` failing with a ``TypeError`` on prompts whose ``output_format``
  is a JSON object.
* Fixed ``evaluate`` scoring only the first event of an answer that is a list
  while the ground truth is an object. The scores of such answers change.
* Fixed ``evaluate`` running out of memory on long entries. ROUGE-L now needs
  memory proportional to the text length, and its scores are unchanged.

Testing, Documentation & Docker
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* Added two tests against the real ModernBERT model and the real OpenAI API. They
  only run with ``pytest -m integration``.
* ``src/evaluation-list.py`` and the examples in the documentation use the
  directories of this project, ``dataset/`` and ``results/final/``.
* The Docker image includes ``prompt-with-knowledge/`` and never ``src/.env``.

0.0.2
-----

First packaged release.

* Split the two scripts into the ``llm_forensic_timeline`` package: ``metrics``,
  ``evaluation``, ``runner``, and ``cli``.
* Added BERTScore through ``modern-bert-score``, with
  ``LazerLambda/ModernBERT-large-ModBERTScore-19`` and baseline rescaling, as
  the semantic-aware complement to BLEU and ROUGE.
* Added the ``llm-forensic-timeline`` command with the ``run`` and ``evaluate``
  subcommands.
* Added a pytest suite, Sphinx documentation, and GitHub Actions workflows for
  testing and for publishing to PyPI through OIDC Trusted Publishing.
