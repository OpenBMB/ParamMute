"""Backwards-compatible entrypoint delegating to `eval_CoFaithfulQA.py`.

Preserves all original CLI arguments and exported scoring symbols while ensuring
both evaluation entrypoints stay in lockstep.
"""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from eval_CoFaithfulQA import (  # noqa: E402, F401
    _acc_score,
    _exact_match_score,
    _f1_score,
    _rougel_score,
    call_llama,
    create_log_path,
    eval,
    get_score,
    get_score_with_paramatric,
    main,
    normalize_answer,
    qa_to_prompt,
    qa_to_prompt_baseline,
    run_vllm_infer,
    str2bool,
)

if __name__ == "__main__":
    main()
