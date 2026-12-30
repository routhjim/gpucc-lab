# scripts/llmrw: an LLM pre-compile step for the loop recognisers

Work in progress; docs/llm-rewrite.md will carry the description and the results.

    llmrw.py inventory examples/units.json     # every loop: accepted by a recogniser, or why not
    llmrw.py prompts   examples/units.json     # one prompt per function with a rejected innermost loop
    llmrw.py check     examples/units.json     # verify the replies, write the sidecar files
