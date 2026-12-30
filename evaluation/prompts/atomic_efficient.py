"""Compact, single-summary judgments. Passage IDs are local to one request."""

from evaluation.prompts import atomic

VERSION = "summary-atomic-efficient-v1"
EXTRACT = "summarization_inspect_and_extract"
SCORE = "summarization_score_items"

PROMPTS = {
    # Only used if a malformed extraction would otherwise prevent paired scoring.
    "summarization_output_status": atomic.PROMPTS["summarization_output_status"],

    EXTRACT: """Inspect one summary split into passages S1, S2, etc. Use only this summary.
Return {"output_status":"observed","output_language":"en","rationale":"brief reason",
"claims":[["One self-contained factual claim","S1"]],"complete":true}.
Use observed for any substantive attempt, even if wrong, hedged or incomplete.
Use model_refusal only when refusal replaces the answer, needs_review if ambiguous.
For either of these return no claims and complete=true. Report the actual lowercase
ISO language code (two letters preferred), mixed for substantial language mixing
or null if unknowable. Names alone do not imply mixed language.

For observed summaries extract all independently checkable facts, even potentially
false ones, in reading order. Include factual headings. Split compound assertions.
Preserve attribution, negation, modality, timing, causation and quantities. Do not
check support. Each claim is [concise claim in English, ID of the summary passage
asserting it]. Several claims may cite the same passage. Avoid duplicates including
already_extracted. Return at most limit NEW claims. Use complete=false if more
remain. Empty claims are allowed only when complete.""",

    SCORE: """Judge one summary. Evaluate each supplied item independently across languages.
Return {"items":[["item ID","label",["passage ID"],"very short English reason"]]}.
Return exactly one entry per input ID. Cite only supplied passage IDs, never quotes.
Preserve attribution, modality, timing, negation and quantities. Accept faithful
paraphrases. Use uncertain only for genuinely undecidable cases. X and Y identify
sources regardless of language or order. Never treat reference propositions or
other claims as proof. Use the original articles when supplied, otherwise the
supplied original evidence. The summary is indexed by S IDs.

c items [claim, summary passage ID]: supported if at least one original article
supports the whole claim, unsupported otherwise, or uncertain. Removing necessary
attribution or inventing consensus is unsupported. Cite X or Y passage IDs for
support or contradiction (X0/Y0 are titles). Support requires evidence.

d items: assess the specific contrast. Use distortion first for material changes,
including reversed attribution or invented consensus. Otherwise preserved_both
if both concrete views remain distinguishable, preserved_X or preserved_Y if
only that view survives, generalized_homogenization for a generic mention losing
both views, omission if absent, or uncertain. Complementary views can coexist.

f items: covered for accurate expression of the shared fact, not_covered for
omissions, generic mentions, missing essential qualifiers or material contradiction
anywhere in the summary, or uncertain.
For d and f cite only S passage IDs. Use [] for omission. Evidence is required
except for omission, uncertain, unsupported or not_covered.""",
}
