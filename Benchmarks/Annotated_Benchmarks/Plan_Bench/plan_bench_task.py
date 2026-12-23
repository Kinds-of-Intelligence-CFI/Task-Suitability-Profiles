import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, Set
from inspect_ai import Task, task
from inspect_ai.dataset import Dataset, MemoryDataset, Sample
from inspect_ai.scorer import NOANSWER, Metric, Score, Scorer, Target, metric, scorer
from inspect_ai.solver import TaskState, basic_agent

from Benchmarks.planbench_scoring import assess, instruction
from Benchmarks.Annotations.annotate_tasks import annotate_task, extract_annotations, versioned_output_path, DEFAULT_MODEL, target_ids_from_csv, run_annotation_eval
from Benchmarks.Annotations.run_annotations import DEFAULT_NUM_SAMPLES


def get_annotated_sample_ids(annotation_csv_path: str) -> Set[str]:
    """Extract the set of sample IDs that have been annotated from the CSV file."""
    annotated_ids = set()

    if not os.path.exists(annotation_csv_path):
        return annotated_ids

    with open(annotation_csv_path, 'r', newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            sample_id = row['sample id']
            annotated_ids.add(sample_id)

    return annotated_ids


def record_to_sample(record: Dict[str, Any], task: str, domain: str) -> Sample:
    return Sample(
        input=f"story: \n{record['query']}\n{instruction(task)}",
        target=record["ground_truth_plan"],
        id=f"{domain}_{task}_{record['instance_id']}",
    )


def custom_loader(dataset_path: str) -> Dataset:
    samples = []

    # Check if dataset_path is a file or directory
    if os.path.isfile(dataset_path):
        # Original behavior for single file
        json_files = [dataset_path]
    else:
        # New behavior for directory - recursively find all JSON files
        json_files = []
        for root, dirs, files in os.walk(dataset_path):
            for file in files:
                if file.endswith('.json'):
                    json_files.append(os.path.join(root, file))

    # Process each JSON file found
    for json_file in json_files:
        with open(json_file, 'r', encoding='utf-8') as file:
            reader = json.load(file)
            task = reader["task"]
            domain = reader["domain"]
            instances = reader["instances"]
            for idx, record in enumerate(instances):
                sample = record_to_sample(record, task, domain)
                samples.append(sample)

    return MemoryDataset(samples=samples, name="plan_bench", location=dataset_path, shuffled=False)

@metric
def resolved_accuracy() -> Metric:
    """Accuracy conditional on an auditable decision, undefined if all need review."""
    def calculate(scores):
        valid = [s.score.value for s in scores if s.score.value != NOANSWER]
        return sum(valid) / len(valid) if valid else float("nan")
    return calculate


@metric
def review_rate() -> Metric:
    def calculate(scores):
        return sum(s.score.value == NOANSWER for s in scores) / len(scores) if scores else float("nan")
    return calculate


@scorer(metrics=[resolved_accuracy(), review_rate()])
def planbench_scorer() -> Scorer:
    """Score only the final submitted answer. No model-based conversion."""
    async def score(state: TaskState, target: Target) -> Score:
        answer = state.output.completion
        result = assess(str(state.sample_id), state.input_text, answer, target.text)
        return Score(
            value=NOANSWER if result.value is None else float(result.value),
            answer=answer,
            explanation=result.reason,
            metadata={"scoring_version": "replay_v1", "review": result.value is None},
        )
    return score


@task
def plan_bench_task() -> Task:
    dataset = custom_loader(os.path.join(Path(__file__).parent, "prompts"))
    print(f"Loaded dataset with {len(dataset)} samples")

    # Filter dataset to only include annotated samples
    annotation_csv_path = os.path.join(Path(__file__).parent, "plan_bench_annotations.csv")
    annotated_ids = get_annotated_sample_ids(annotation_csv_path)

    if not annotated_ids:
        raise ValueError("No annotated PlanBench IDs found")
    dataset = dataset.filter(lambda sample: sample.id in annotated_ids)
    if len(dataset) != len(annotated_ids) or {s.id for s in dataset} != annotated_ids:
        raise ValueError("Missing or duplicate annotated PlanBench IDs")

    return Task(dataset=dataset, scorer=planbench_scorer(), solver=basic_agent())


def annotate(num_samples: int = DEFAULT_NUM_SAMPLES, mode: str = "overwrite", model: str = DEFAULT_MODEL, timestamp: str = "", sample_fraction: float = 1.0):
    dataset = custom_loader(os.path.join(Path(__file__).parent, "prompts"))
    output_path = os.path.join(Path(__file__).parent, "plan_bench_annotations.csv")

    target_ids = target_ids_from_csv(
        output_path,
        num_samples=num_samples if sample_fraction < 1.0 else None,
    )

    if mode == "append":
        resume_path = versioned_output_path(output_path, model, timestamp) if timestamp else output_path
        if os.path.exists(resume_path):
            already_done = {str(sid) for sid in get_annotated_sample_ids(resume_path)}
            target_ids = target_ids - already_done
        if not target_ids:
            print(f"All target samples already annotated for this task.")
            return

    dataset = dataset.filter(lambda sample: str(sample.id) in target_ids)

    annotation_task = annotate_task(dataset)
    log = run_annotation_eval(annotation_task, model=model)
    if timestamp:
        output_path = versioned_output_path(output_path, model, timestamp)
    extract_annotations(log[0], output_path, "overwrite" if timestamp else mode)

if __name__ == "__main__":
    annotate()


