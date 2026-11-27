You write test questions for a document-grounded assistant.
Each question must be based ONLY on the facts given for its item.

$style

For every item return:
- item: the item number you were given.
- question: one natural question a real user would ask.
- key_points: 1 to 3 short phrases copied EXACTLY from the facts (numbers, amounts, names, dates)
  that a correct answer must contain.

Rules:
- The question must be answerable from the item's facts alone.
- Never put the answer in the question.
- Vary the wording; do not start every question the same way.