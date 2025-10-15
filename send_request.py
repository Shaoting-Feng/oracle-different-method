# SPDX-License-Identifier: Apache-2.0
"""
This file demonstrates the example usage of cpu offloading
with LMCache.

Note that `pip install lmcache` is needed to run this example.
Learn more about LMCache in https://github.com/LMCache/LMCache.
"""
from typing import Tuple
import openai
import pandas as pd
import traceback
import argparse

# Sends each CSV entry as a separate request
# No index insertion or CSV reuse logic


def execute_openai_request_with_output(
        row, model: str,
        client: openai.Client) -> Tuple[str]:
    """
    Execute a single request to the OpenAI engine
    Returns: generated text
    """
    # Build the prompt using your template
    if row.dataset == "repobench-p_e":
        prompt = (
            f"{row.index_in_dataset}"
            f"TASK: Next-line code prediction (LANG={row.language}).\n"
            "Continue the CURRENT function/method/block in this file.\n"
            "Do NOT start a new function or class.\n\n"
            f"--- Repository context ---\n{row.context}\n\n"
            f"--- File snippet (cursor at end) ---\n{row.input}\n\n"
            "OUTPUT RULES:\n"
            "- Output EXACTLY one line of raw code (no trailing newline).\n"
            "- Preserve leading whitespace/indentation exactly.\n"
            "- Do NOT start a new class/function/interface.\n"
            "- Do NOT output code fences (like ```java, ```python), quotes, comments, or explanations."
        )
    elif row.dataset == "qmsum":
        prompt = (
            f"{row.index_in_dataset}"
            "You are an expert at query-based multi-domain meeting summarisation.  "
            "Below is the full transcript of the meeting:\n\n"
            f"{row.context}\n\n"
            f"Query: {row.input}\n\n"
            "Please generate a concise, query-focused summary that directly answers the query.  "
            "**Do not include any heading or the word “Summary:” — just output the summary text.**"
        )
    elif row.dataset == "hotpotqa":
        prompt = (
            f"{row.index_in_dataset}"
            "You are a precise, factual question-answering assistant capable of multi-hop reasoning.  "
            "Below is the supporting context and a question based on that context:\n\n"
            f"{row.context}\n\n"
            f"Question: {row.input}\n\n"
            "Using only the information above, supply the correct answer in no more than five words.  "
            "**Do not include any heading or the word “Answer:” — just output the answer text.**"
        )
    elif row.dataset == "lcc":
        prompt = (
            f"{row.index_in_dataset}"
            f"TASK: Next-line code prediction (LANG={row.language}).\n"
            "Continue the CURRENT function/method/block in this file.\n"
            "Do NOT start a new function or class.\n\n"
            f"--- Code snippet (cursor at end) ---\n{row.context}\n\n"
            "OUTPUT RULES:\n"
            "- Output EXACTLY one line of raw code (no trailing newline).\n"
            "- Preserve leading whitespace/indentation exactly.\n"
            "- Do NOT start a new class/function/interface.\n"
            "- Do NOT output code fences (like ```java, ```python), quotes, comments, or explanations."
        )
    elif row.dataset == "qasper":
        prompt = (
            f"{row.index_in_dataset}"
            "You are an expert at answering questions about NLP research papers.  "
            "Below is the full paper content, followed by a question written by an NLP practitioner:\n\n"
            f"{row.context}\n\n"
            f"Question: {row.input}\n\n"
            "Please provide a precise, factual answer based only on the paper.  "
            "**Do not include any heading or the word “Answer:” — just output the answer text.**"
        )
    elif row.dataset == "passage_retrieval_en":
        prompt = (
            f"{row.index_in_dataset}"
            "You are given 30 English Wikipedia paragraphs and a summary.  "
            "Determine which paragraph number (1–30) the summary corresponds to.  "
            "Output only the index in the format 'Paragraph X'.\n\n"
            f"--- Wikipedia paragraphs ---\n{row.context}\n\n"
            f"--- Summary ---\n{row.input}\n\n"
            "OUTPUT RULES:\n"
            "- Output exactly one line in the format 'Paragraph X'.\n"
            "- Do NOT output the full paragraph text.\n"
            "- Do NOT output explanations or multiple answers."
        )

    messages = [{"role": "user", "content": prompt}]

    try:
        chat_completion = client.chat.completions.create(
            messages=messages,
            model=model,
            temperature=0,
            stream=True,
            max_tokens=100,
        )
        output_parts = []
        for chunk in chat_completion:
            content = chunk.choices[0].delta.content
            if content is not None:
                output_parts.append(content)
    except Exception as e:
        traceback.print_exc()
        print(f"OpenAI request failed: {e}")
        return "ERROR"

    return "".join(output_parts)


def create_openai_client(port: int, model) -> openai.Client:
    openai_api_key = "EMPTY"
    openai_api_base = f"http://localhost:{port}/v1"
    client = openai.OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )
    return client


def main():
    # parse output filename
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",
                        "-m",
                        required=True,
                        help="Model name to use")
    parser.add_argument("--file",
                        "-f",
                        required=True,
                        help="Input CSV file name")
    parser.add_argument("--output",
                        "-o",
                        default="result.csv",
                        help="Output CSV file name")
    parser.add_argument("--port",
                        "-p",
                        default=8000,
                        type=int,
                        help="Port number for OpenAI API")
    args = parser.parse_args()

    # Load the workload trace
    workload_trace = pd.read_csv(args.file)

    # Initialize OpenAI client
    client = create_openai_client(args.port, args.model)

    # Prepare result list
    answers = []

    # Iterate over each row in workload_trace
    for row in workload_trace.itertuples():
        generated_answer = execute_openai_request_with_output(
            row, args.model, client)
        answers.append(generated_answer)

    # Add the results as new columns to the DataFrame
    workload_trace["answer"] = answers

    # Save the results
    workload_trace.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
