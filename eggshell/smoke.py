from inspect_ai.model import get_model


async def readme_text(brief, history):
    reply = await get_model().generate(
        "Write one sentence describing a small Python project for its README."
    )
    return reply.completion
