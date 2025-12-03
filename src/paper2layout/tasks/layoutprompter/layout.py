import os

from openai import OpenAI

from paper2layout.utils.const import DUMMY_LAYOUT, GPT5Params
from paper2layout.utils.schema import HTMLLayout

from .parsing import string_to_html_layout
from .serialization import LAYOUT_GENERATION_PREAMBLE


def _process_gpt_response(client: OpenAI, model: str, user_prompt: str) -> list[HTMLLayout]:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": LAYOUT_GENERATION_PREAMBLE},
            {"role": "user", "content": user_prompt}
        ],
        max_completion_tokens=GPT5Params.MAX_TOKENS.value,
        frequency_penalty=GPT5Params.FREQUENCY_PENALTY.value,
        presence_penalty=GPT5Params.PRESENCE_PENALTY.value,
        n=GPT5Params.NUM_RETURNS.value,
        seed=GPT5Params.SEED.value,
        reasoning_effort="low", # minimal, low, medium, high
    )

    print(f"prompt_tokens : {response.usage.prompt_tokens}")
    print(f"completion_tokens : {response.usage.completion_tokens}")
    print(f"total_tokens : {response.usage.total_tokens}")
    html_layouts = []
    for choice in response.choices:
        try:
            html_layout = string_to_html_layout(choice.message.content)
        except Exception as e:
            print(f"Error parsing HTML layout: {e}")
            html_layout = HTMLLayout.from_dict(DUMMY_LAYOUT)
        html_layouts.append(html_layout)
    return html_layouts

def generate_layout(user_prompt: str, model: str) -> list[HTMLLayout]:
    """
    Detailed layout processing function that either loads from a file or generates a new detailed layout.

    Parameters:
    - user_prompt (str): The prompt for generating the detailed layout.
    - model (str): Model identifier for GPT requests.

    Returns:
    - HTMLLayout: The processed detailed layout.
    """
    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
    )
    assert user_prompt is not None, "The variable 'user_prompt' is None. Please provide a valid prompt."
    html_layouts = _process_gpt_response(client, model, user_prompt)
    return html_layouts
