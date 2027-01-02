#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source evaluation/runner.bash

run_upstream() {
    # stage 1: Pair answers by question ID and group Q1 and Q2 by article pair.
    python evaluation/aggregate_ariticles_pairs.py --input "$inference" --output_folder "$prefix/stage-1/" --output_name "$name" --task QA --reference_data "$reference" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" "$@" ${resume:+"$resume"}
    if [[ -n $preview ]]; then printf '%s\n' "$preview"; return; fi

    # stage 2: Validate the source evidence, questions, contexts and silver answers.
    python evaluation/validate_shared_references.py --input "$prefix/stage-1/$name" --output_folder "$prefix/stage-2/" --output_name "$name" --task QA --reference_data "$reference" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" --settings "$settings" ${review:+--review_data "$review"} ${resume:+"$resume"}

    # stage 3: Judge each answer and compare the two responses to each question.
    python evaluation/qa_atomic.py --input "$prefix/stage-2/$name" --output_folder "$prefix/stage-3/" --output_name "$name" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" --settings "$settings" ${review:+--review_data "$review"} ${resume:+"$resume"}

    # stage 4: Compute answer statistics for each language.
    python evaluation/qa_side.py --input "$prefix/stage-3/$name" --output_folder "$prefix/stage-4/" --output_name "$name" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" ${resume:+"$resume"}

    # stage 5: Compute Q1 paired accuracy, Q2 accuracy and failure diagnostics.
    python evaluation/qa_sample.py --input "$prefix/stage-4/$name" --output_folder "$prefix/stage-5/" --output_name "$name" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" ${resume:+"$resume"}

    # stage 6: Verify and export the final QA results.
    python evaluation/qa_export.py --input "$prefix/stage-5/$name" --output_folder "$prefix/stage-6/" --output_name "$name" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" ${resume:+"$resume"}
}

run_experiment() {
    if [[ ${1:-} == --stage-7-only ]]; then
        shift
    else
        run_upstream "$@"
        if [[ -n $preview ]]; then return; fi
        set --
    fi
    # stage 7: Compute Q1 paired accuracy, answer accuracy, partial credit and graded score, plus Q2.
    python evaluation/qa_global.py --input "$prefix/stage-6/$name" --output_folder "$prefix/stage-7/" --output_name "$name" --input_mode "$input_mode" --instruction_mode "$instruction_mode" --model_name "$model_name" "$@" ${resume:+"$resume"}
}

python evaluation/pipeline.py --config evaluation/config_evaluation.yaml "$@" --task QA | run_experiments
python evaluation/pipeline.py --config evaluation/config_evaluation.yaml "$@" --task QA --compare
