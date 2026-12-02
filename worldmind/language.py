"""Convert Chinese or English instructions into known simulation skills."""

from contextlib import closing
from http.client import HTTPConnection, HTTPException
import json
import re
import unicodedata


CUBE = r"(?:立方体|方块|物块|它)"
PUSH_WORD = r"(?:推到|推至|推向|推动|推送|推)"
GRASP_WORD = r"(?:抓取|抓住|抓起|夹取|夹起|拿起|抬起|提起|提升)"
GRASP_CHINESE = rf"(?:把|将)?{CUBE}?{GRASP_WORD}{CUBE}?(?:并(?:将)?{CUBE}?(?:抬起|提起|提升){CUBE}?)?"
PUSH_CHINESE = rf"(?:把|将)?{CUBE}?{PUSH_WORD}{CUBE}?(?:(?:到|至|向)?目标(?:区域|区|点)?)?"
ENGLISH_OBJECT = r"(?:(?:the |a )?(?:cube|block)|it)"
SKILLS = {
    "push": (
        "Push the cube to the marked tabletop target",
        re.compile(rf"{PUSH_CHINESE}|push(?: {ENGLISH_OBJECT})?(?: (?:to|into) (?:the )?(?:goal|target)(?: area)?)?"),
    ),
    "grasp": (
        "Grip and lift the cube from its current tabletop position",
        re.compile(rf"{GRASP_CHINESE}|(?:grasp|lift|pick up)(?: {ENGLISH_OBJECT})?"),
    ),
}
TOOL_NAME = "plan_manipulation"
STEP_SEPARATOR = re.compile(r"\s*(?:[,;、]?\s*(?:然后|接着|再|\bthen\b)|[,;、])\s*")


def validate_plan(steps):
    if (
        not isinstance(steps, (list, tuple))
        or not 1 <= len(steps) <= 2
        or any(not isinstance(step, str) or step not in SKILLS for step in steps)
        or (len(steps) == 2 and tuple(steps) != ("push", "grasp"))
    ):
        raise ValueError("Supported plans are push, grasp, and push followed by grasp (推动后抓取).")
    return tuple(steps)


def instruction_text(instruction):
    if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 1000:
        raise ValueError("Enter a task instruction between 1 and 1000 characters.")
    return instruction.strip()


def recognized_steps(text):
    text = unicodedata.normalize("NFKC", text).lower().rstrip("。.!！")
    text = re.sub(r"^(?:请\s*|please\s+)?(?:先\s*|first\s+)?", "", text)
    steps = []
    for part in STEP_SEPARATOR.split(text):
        step = next((name for name, (_, pattern) in SKILLS.items() if pattern.fullmatch(part)), None)
        if step is None:
            return None
        steps.append(step)
    return steps


def parse_instruction(instruction):
    steps = recognized_steps(instruction_text(instruction))
    if steps is None:
        raise ValueError("Use a supported instruction such as push the cube, grasp it, or push then grasp.")
    return validate_plan(steps)


def decode_steps(arguments):
    if not isinstance(arguments, dict) or set(arguments) != {"steps"}:
        raise ValueError("A simulation plan must contain only steps.")
    return validate_plan(arguments["steps"])


def decode_tool_plan(response):
    try:
        calls = response["message"]["tool_calls"]
        if not isinstance(calls, list) or len(calls) != 1:
            raise ValueError
        function = calls[0]["function"]
        if function["name"] != TOOL_NAME:
            raise ValueError
        arguments = function["arguments"]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("The Ollama model must return one plan_manipulation tool call.") from exc
    return decode_steps(arguments)


def ollama_plan(instruction, model, *, output_format="tools", port=11434):
    if output_format not in ("tools", "json"):
        raise ValueError("Ollama output format must be tools or json.")
    instruction = instruction_text(instruction)
    known = recognized_steps(instruction)
    expected = validate_plan(known) if known is not None else None
    skills = ". ".join(f"{name}: {description}" for name, (description, _) in SKILLS.items())
    schema = {
        "type": "object",
        "properties": {"steps": {
            "type": "array", "items": {"type": "string", "enum": list(SKILLS)}, "maxItems": 2,
        }},
        "required": ["steps"],
        "additionalProperties": False,
    }
    system = (f"Plan a cube manipulation task in one simulation scene. Skills: {skills}. "
              "Valid plans are push, grasp, and push followed by grasp. Preserve the requested order.")
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 2048, "num_gpu": 0, "num_predict": 256},
    }
    if output_format == "json":
        system += (' Return only a JSON object. For push then grasp, return {"steps":["push","grasp"]}.'
                   ' For unsupported, negated, or ambiguous requests return {"steps":[]}.')
        payload["format"] = schema
        payload["options"]["num_predict"] = 576
    else:
        system += (" Call plan_manipulation exactly once for a supported instruction. "
                   "For 先推到目标区，再抓起立方体, return both push and grasp. "
                   "Reject unsupported, negated, or ambiguous requests without a tool call.")
        payload["tools"] = [{"type": "function", "function": {
            "name": TOOL_NAME, "description": "Select the ordered simulation skills", "parameters": schema,
        }}]
    payload["messages"] = [{"role": "system", "content": system}, {"role": "user", "content": instruction}]
    try:
        with closing(HTTPConnection("127.0.0.1", port, timeout=150)) as connection:
            connection.request("POST", "/api/chat", json.dumps(payload), {"Content-Type": "application/json"})
            response = connection.getresponse()
            result = json.load(response)
            if response.status != 200:
                detail = result.get("error") if isinstance(result, dict) else None
                raise RuntimeError(f"Ollama returned HTTP {response.status}: {detail or response.reason}")
    except (OSError, HTTPException, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read a response from local Ollama: {exc}") from exc
    if output_format == "json":
        try:
            arguments = json.loads(result["message"]["content"])
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("The Ollama model did not return a valid structured plan.") from exc
        plan = decode_steps(arguments)
    else:
        plan = decode_tool_plan(result)
    if expected is not None and plan != expected:
        raise ValueError("The Ollama plan omits or changes a skill in the requested instruction.")
    return plan

