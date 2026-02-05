#!/usr/bin/env python3
"""
vLLM-SR (Semantic Router) Inference Runner for SWE-bench.

This script runs inference on SWE-bench dataset using vLLM-SR service,
which provides semantic routing to multiple backend models.

Usage:
    # Basic usage with vLLM-SR
    python -m swebench.inference.run_vllm_sr \
        --dataset_name_or_path princeton-nlp/SWE-bench_Lite \
        --split test \
        --output_dir ./outputs \
        --model vLLM-SR-MoM

    # With specific vLLM server (direct, no routing)
    python -m swebench.inference.run_vllm_sr \
        --dataset_name_or_path princeton-nlp/SWE-bench_Lite \
        --split test \
        --output_dir ./outputs \
        --model DeepSeek-V3.2 \
        --base_url http://localhost:8002

Environment Variables:
    VLLM_SR_BASE_URL: Base URL for vLLM-SR service (default: http://localhost:8899)
    VLLM_API_KEY: API key if required (default: EMPTY)
    VLLM_SR_CONCURRENCY: Number of concurrent requests (default: 8)
    VLLM_SR_TIMEOUT: Request timeout in seconds (default: 600)

Available Models via vLLM-SR (port 8899):
    - openai/gpt-oss-120b
    - DeepSeek-V3.2  
    - Qwen/Qwen3-235B
    - GLM-4.7
    - Kimi-K2-Thinking

Direct vLLM Models (port 8002):
    - Same models as above, but without routing
"""

import json
import os
import logging
import traceback
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import sleep

import numpy as np
from datasets import load_dataset, load_from_disk
from tqdm.auto import tqdm

try:
    from openai import OpenAI
    import openai
except ImportError:
    raise ImportError("openai package is required. Install with: pip install openai")

from swebench.inference.make_datasets.utils import extract_diff

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# Default context window limits for different models
MODEL_LIMITS = {
    "vLLM-SR-MoM": 128_000,         # vLLM-SR routing (uses best model)
    "openai/gpt-oss-120b": 128_000,
    "DeepSeek-V3.2": 128_000,
    "Qwen/Qwen3-235B": 128_000,
    "GLM-4.7": 128_000,
    "Kimi-K2-Thinking": 128_000,
    "default": 128_000,
}


class VLLMSRClient:
    """Client for vLLM-SR (Semantic Router) API calls."""
    
    def __init__(
        self,
        base_url: str = None,
        api_key: str = None,
        model: str = "vLLM-SR-MoM",
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_tokens: int = 8192,
        timeout: int = 600,
        concurrency: int = 8,
    ):
        # Configuration from environment or parameters
        self.base_url = base_url or os.getenv("VLLM_SR_BASE_URL", "http://localhost:8899")
        self.api_key = api_key or os.getenv("VLLM_API_KEY", "EMPTY")
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = int(os.getenv("VLLM_SR_TIMEOUT", timeout))
        self.concurrency = int(os.getenv("VLLM_SR_CONCURRENCY", concurrency))
        
        # Initialize OpenAI client
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=f"{self.base_url}/v1",
            timeout=self.timeout,
        )
        
        logger.info(f"vLLM-SR Client initialized:")
        logger.info(f"  - base_url: {self.base_url}")
        logger.info(f"  - model: {self.model}")
        logger.info(f"  - temperature: {self.temperature}")
        logger.info(f"  - top_p: {self.top_p}")
        logger.info(f"  - max_tokens: {self.max_tokens}")
        logger.info(f"  - timeout: {self.timeout}s")
        logger.info(f"  - concurrency: {self.concurrency}")
    
    def call_single(self, prompt: str, retry_count: int = 3) -> tuple[str, dict]:
        """
        Call vLLM-SR API with a single prompt.
        
        Args:
            prompt: The input prompt text
            retry_count: Number of retries on failure
            
        Returns:
            Tuple of (response_text, metadata_dict)
        """
        if retry_count <= 0:
            logger.warning("Max retries reached, returning empty response")
            return "", {"error": "max_retries_reached"}
        
        try:
            # Parse prompt into system and user messages
            # SWE-bench format: first line is system message, rest is user message
            lines = prompt.split("\n", 1)
            system_message = lines[0] if lines else ""
            user_message = lines[1] if len(lines) > 1 else prompt
            
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ]
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
            )
            
            content = response.choices[0].message.content if response.choices else ""
            
            metadata = {
                "model": response.model,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                    "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                    "total_tokens": response.usage.total_tokens if response.usage else 0,
                }
            }
            
            return content or "", metadata
            
        except (
            openai.APIError,
            openai.RateLimitError,
            openai.InternalServerError,
            openai.APIStatusError,
            openai.APITimeoutError,
            openai.APIConnectionError,
        ) as e:
            logger.warning(f"API error: {repr(e)}, retrying...")
            sleep(5)
            return self.call_single(prompt, retry_count - 1)
        except Exception as e:
            logger.error(f"Unexpected error: {repr(e)}")
            traceback.print_exc()
            return "", {"error": str(e)}


def vllm_sr_inference(
    test_dataset,
    model_name: str,
    output_file: Path,
    existing_ids: set,
    base_url: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    concurrency: int,
    timeout: int,
):
    """
    Run inference on SWE-bench dataset using vLLM-SR.
    
    Args:
        test_dataset: HuggingFace dataset to process
        model_name: Model name to use
        output_file: Path to output JSONL file
        existing_ids: Set of already processed instance IDs
        base_url: vLLM-SR server URL
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        max_tokens: Maximum tokens to generate
        concurrency: Number of concurrent requests
        timeout: Request timeout in seconds
    """
    # Initialize client
    client = VLLMSRClient(
        base_url=base_url,
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        timeout=timeout,
        concurrency=concurrency,
    )
    
    # Filter out already processed instances
    dataset_to_process = [
        datum for datum in test_dataset 
        if datum["instance_id"] not in existing_ids
    ]
    
    logger.info(f"Processing {len(dataset_to_process)} instances (skipping {len(existing_ids)} already done)")
    
    def process_instance(datum):
        """Process a single instance."""
        instance_id = datum["instance_id"]
        prompt = datum["text"]
        
        try:
            full_output, metadata = client.call_single(prompt)
            model_patch = extract_diff(full_output)
            
            result = {
                "instance_id": instance_id,
                "model_name_or_path": model_name,
                "full_output": full_output,
                "model_patch": model_patch,
                "metadata": metadata,
            }
            return result
        except Exception as e:
            logger.error(f"Error processing {instance_id}: {repr(e)}")
            return {
                "instance_id": instance_id,
                "model_name_or_path": model_name,
                "full_output": "",
                "model_patch": None,
                "error": str(e),
            }
    
    # Process instances concurrently
    results = []
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {
            executor.submit(process_instance, datum): datum["instance_id"]
            for datum in dataset_to_process
        }
        
        with tqdm(total=len(futures), desc=f"vLLM-SR Inference ({model_name})") as pbar:
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                
                # Write result immediately to file (incremental saving)
                with open(output_file, "a+") as f:
                    print(json.dumps(result), file=f, flush=True)
                
                pbar.update(1)
    
    logger.info(f"Completed {len(results)} instances")
    return results


def main(
    dataset_name_or_path: str,
    split: str,
    model: str,
    output_dir: str,
    base_url: str = None,
    temperature: float = 0.2,
    top_p: float = 0.95,
    max_tokens: int = 8192,
    concurrency: int = 8,
    timeout: int = 600,
    shard_id: int = None,
    num_shards: int = None,
):
    """Main entry point for vLLM-SR inference."""
    
    # Determine base URL
    if base_url is None:
        # Use vLLM-SR routing by default
        base_url = os.getenv("VLLM_SR_BASE_URL", "http://localhost:8899")
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Construct output filename
    model_nickname = model.replace("/", "__")
    dataset_nickname = dataset_name_or_path.split("/")[-1]
    output_file = output_dir / f"{model_nickname}__{dataset_nickname}__{split}"
    
    if shard_id is not None and num_shards is not None:
        output_file = Path(str(output_file) + f"__shard-{shard_id}__num_shards-{num_shards}")
    
    output_file = Path(str(output_file) + ".jsonl")
    
    logger.info(f"Output file: {output_file}")
    
    # Load existing results
    existing_ids = set()
    if output_file.exists():
        with open(output_file) as f:
            for line in f:
                try:
                    data = json.loads(line)
                    existing_ids.add(data["instance_id"])
                except:
                    pass
        logger.info(f"Found {len(existing_ids)} existing results")
    
    # Load dataset
    logger.info(f"Loading dataset: {dataset_name_or_path}")
    if Path(dataset_name_or_path).exists():
        dataset = load_from_disk(dataset_name_or_path)
    else:
        dataset = load_dataset(dataset_name_or_path)
    
    if split not in dataset:
        raise ValueError(f"Invalid split '{split}' for dataset. Available: {list(dataset.keys())}")
    
    dataset = dataset[split]
    logger.info(f"Loaded {len(dataset)} instances from split '{split}'")
    
    # Sort by text length for efficiency
    if "text" in dataset.column_names:
        lens = np.array(list(map(len, dataset["text"])))
        dataset = dataset.select(np.argsort(lens))
    
    # Apply sharding if specified
    if shard_id is not None and num_shards is not None:
        dataset = dataset.shard(num_shards, shard_id, contiguous=True)
        logger.info(f"Shard {shard_id}/{num_shards}: {len(dataset)} instances")
    
    # Filter by model context limit
    model_limit = MODEL_LIMITS.get(model, MODEL_LIMITS["default"])
    # Rough estimate: 4 chars per token
    char_limit = model_limit * 4
    original_len = len(dataset)
    dataset = dataset.filter(
        lambda x: len(x.get("text", "")) <= char_limit,
        desc="Filtering by length",
        load_from_cache_file=False,
    )
    if len(dataset) < original_len:
        logger.warning(f"Filtered {original_len - len(dataset)} instances exceeding context limit")
    
    # Run inference
    vllm_sr_inference(
        test_dataset=dataset,
        model_name=model,
        output_file=output_file,
        existing_ids=existing_ids,
        base_url=base_url,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        concurrency=concurrency,
        timeout=timeout,
    )
    
    logger.info("Done!")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    
    parser.add_argument(
        "--dataset_name_or_path",
        type=str,
        required=True,
        help="HuggingFace dataset name or local path (e.g., princeton-nlp/SWE-bench_Lite)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to use (default: test)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="vLLM-SR-MoM",
        help="Model name. Use 'vLLM-SR-MoM' for semantic routing, or specific model name",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Output directory for results",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default=None,
        help="vLLM server base URL. Default: http://localhost:8899 (vLLM-SR) or set via VLLM_SR_BASE_URL",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (default: 0.2)",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
        help="Top-p sampling parameter (default: 0.95)",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=8192,
        help="Maximum tokens to generate (default: 8192)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Number of concurrent requests (default: 8)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Request timeout in seconds (default: 600)",
    )
    parser.add_argument(
        "--shard_id",
        type=int,
        default=None,
        help="Shard ID for distributed processing",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=None,
        help="Total number of shards",
    )
    
    args = parser.parse_args()
    main(**vars(args))
