"""Local Qwen instruction model. Only the Go client owns tools."""

import os
import time

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

path = os.getenv("PLANNER_MODEL", "planner")
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    path, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
).eval()
api = FastAPI()


class Request(BaseModel):
    system: str = Field(max_length=4096)
    observation: str = Field(max_length=32768)


@api.post("/next")
async def generate(req: Request):
    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": req.system},
            {"role": "user", "content": req.observation},
        ],
        add_generation_prompt=True,
        tokenize=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    start = time.monotonic()
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    output = ids[0, inputs.input_ids.shape[1] :]
    text = tokenizer.decode(output, skip_special_tokens=True)
    print(
        f"generated {len(output)} tokens in {time.monotonic() - start:.3f}s", flush=True
    )
    return {"output": text}


if __name__ == "__main__":
    uvicorn.run(api, host="127.0.0.1", port=18932)
