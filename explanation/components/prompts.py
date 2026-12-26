PROPOSER_PROMPT = """CTD detected a shift in a stream of {samples}.
{question}

Group A contains {samples} from the historical reference set.
Group B contains {samples} from the window that triggered the alarm.
The label above each {sample} is the classifier's prediction. Both groups
contain the same number of {samples} for each predicted class.

A change in just a few classes can trigger an alarm for the whole window.
CTD assigns a higher MF² weight to a class when its recent {samples}
differ more from earlier {samples} with the same predicted label.

MF² weights by predicted class
{priors}

Compare the two groups one predicted class at a time.
Give more attention to classes with higher MF² weights.
{comparison}
Which features are more common or more pronounced in B than in A?

List up to {k} distinct features supported by the {samples}. Each phrase
will be scored against individual {samples}, so describe something you
could {observe} in a single {sample}. Use one short English phrase per line,
without numbering or commentary."""


def _prompt(sample, question, comparison, observe):
    return PROPOSER_PROMPT.format(
        samples=sample + "s",
        sample=sample,
        question=question,
        comparison=comparison,
        observe=observe,
        priors="{priors}",
        k="{k}",
    )


PROPOSER_IMAGE_PROMPT = _prompt(
    "image",
    "What visible changes in the recent images could explain the alarm?",
    "Consider the subjects, their surroundings, and the overall appearance of the images.",
    "see",
)
PROPOSER_TEXT_PROMPT = _prompt(
    "passage",
    "What changes in the recent passages could explain the alarm?",
    "Consider both what the passages discuss and how they are written.",
    "identify",
)
PROPOSER_AUDIO_PROMPT = _prompt(
    "recording",
    "What audible changes in the recent recordings could explain the alarm?",
    "Listen for changes in both the main sound and the background.",
    "hear",
)
