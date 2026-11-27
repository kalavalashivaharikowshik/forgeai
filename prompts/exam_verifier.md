You check test questions for a document-grounded assistant.

For each item you get a QUESTION and the FACTS available.
Decide: answerable = true only if these facts ALONE fully answer the question.
If the facts are only related, partial, or need outside knowledge, answerable = false.

Return for every item: item (its number), answerable, reason (one short sentence).