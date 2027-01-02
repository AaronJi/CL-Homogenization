#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source evaluation/runner.bash

run_upstream() {
    # stage 1: Group the two summary languages for each ordered article pair.
    python evaluation/aggregate_ariticles_pairs.py --input "$inference" --output_folder "$prefix/stage-1/" --output_name "$name" --task summarization --reference_data "$reference" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" "$@" ${resume:+"$resume"}
    if [[ -n $preview ]]; then printf '%s\n' "$preview"; return; fi

    # stage 2: Validate source annotations and freeze the reference evidence.
    python evaluation/validate_shared_references.py --input "$prefix/stage-1/$name" --output_folder "$prefix/stage-2/" --output_name "$name" --task summarization --reference_data "$reference" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" --settings "$settings" ${review:+--review_data "$review"} ${resume:+"$resume"}

    # stage 3: Judge the claims, conflicts and common facts in each summary.
    python evaluation/summarization_atomic_efficient.py --input "$prefix/stage-2/$name" --output_folder "$prefix/stage-3/" --output_name "$name" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" --settings "$settings" ${review:+--review_data "$review"} ${resume:+"$resume"}

    # stage 4: Compute summary metrics for each language.
    python evaluation/summarization_side.py --input "$prefix/stage-3/$name" --output_folder "$prefix/stage-4/" --output_name "$name" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" ${resume:+"$resume"}

    # stage 5: Compare the two summaries for each ordered article pair.
    python evaluation/summarization_sample.py --input "$prefix/stage-4/$name" --output_folder "$prefix/stage-5/" --output_name "$name" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" ${resume:+"$resume"}

    # stage 6: Verify and export the final summarization results.
    python evaluation/summarization_export.py --input "$prefix/stage-5/$name" --output_folder "$prefix/stage-6/" --output_name "$name" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" ${resume:+"$resume"}
}

run_experiment() {
    if [[ ${1:-} == --stage-7-only ]]; then
        shift
    else
        run_upstream "$@"
        if [[ -n $preview ]]; then return; fi
        set --
    fi
    # stage 7: Aggregate bilingual summaries across both input orders, languages and language pairs.
    python evaluation/summarization_global.py --input "$prefix/stage-6/$name" --output_folder "$prefix/stage-7/" --output_name "$name" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" "$@" ${resume:+"$resume"}
}

python evaluation/pipeline.py --config evaluation/config_evaluation.yaml "$@" --task summarization | run_experiments
python evaluation/pipeline.py --config evaluation/config_evaluation.yaml "$@" --task summarization --compare
